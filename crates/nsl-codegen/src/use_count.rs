//! FBIP Phase 2: Use-count pre-pass for codegen.
//!
//! Walks a function's AST before codegen to count how many times each
//! binding (Symbol) is referenced in expressions. Bindings referenced
//! exactly once after definition are "single-use" — the codegen can
//! emit in-place op variants and skip clones for these.

use nsl_ast::arena::AstArena;
use nsl_ast::expr::{ExprKind, FStringPart, SubscriptKind};
use nsl_ast::ExprId;
use nsl_ast::stmt::{Block, StmtKind};
use nsl_ast::StmtId;
use nsl_ast::Symbol;
use std::collections::HashMap;

/// Per-function variable use counts, computed before codegen.
#[derive(Debug, Default)]
pub struct UseCountMap {
    counts: HashMap<Symbol, u32>,
}

impl UseCountMap {
    /// Returns true if `sym` is referenced exactly once in the function body.
    /// Single-use bindings are safe for in-place mutation and clone elision.
    #[inline]
    pub fn is_single_use(&self, sym: &Symbol) -> bool {
        self.counts.get(sym).copied() == Some(1)
    }

    /// Returns the use count for a binding (0 if never referenced).
    #[inline]
    pub fn use_count(&self, sym: &Symbol) -> u32 {
        self.counts.get(sym).copied().unwrap_or(0)
    }
}

/// Count all identifier references in a function body.
pub fn analyze_use_counts(arena: &AstArena, body: &Block) -> UseCountMap {
    analyze_use_counts_stmts(arena, arena.stmts(body.stmts))
}

/// Count all identifier references in a top-level statement list.
pub fn analyze_use_counts_stmts(arena: &AstArena, stmts: &[StmtId]) -> UseCountMap {
    let mut map = UseCountMap::default();
    for &stmt in stmts {
        count_stmt(arena, &mut map.counts, stmt);
    }
    map
}

fn count_stmt(arena: &AstArena, counts: &mut HashMap<Symbol, u32>, stmt: StmtId) {
    match arena.stmt_kind(stmt) {
        StmtKind::VarDecl {
            value: Some(expr), ..
        } => {
            count_expr(arena, counts, *expr);
        }
        StmtKind::VarDecl { value: None, .. } => {}
        StmtKind::Assign { target, value, .. } => {
            count_expr(arena, counts, *target);
            count_expr(arena, counts, *value);
        }
        StmtKind::Expr(expr) => count_expr(arena, counts, *expr),
        StmtKind::Return(Some(expr)) => {
            count_expr(arena, counts, *expr);
        }
        StmtKind::Return(None) => {}
        StmtKind::If {
            condition,
            then_block,
            elif_clauses,
            else_block,
        } => {
            count_expr(arena, counts, *condition);
            count_block(arena, counts, then_block);
            for &(cond, ref block) in arena.elifs(*elif_clauses) {
                count_expr(arena, counts, cond);
                count_block(arena, counts, block);
            }
            if let Some(block) = else_block {
                count_block(arena, counts, block);
            }
        }
        StmtKind::While {
            condition, body, ..
        } => {
            count_expr(arena, counts, *condition);
            count_block(arena, counts, body);
        }
        StmtKind::WhileLet { expr, body, .. } => {
            count_expr(arena, counts, *expr);
            count_block(arena, counts, body);
        }
        StmtKind::For { iterable, body, .. } => {
            count_expr(arena, counts, *iterable);
            count_block(arena, counts, body);
        }
        StmtKind::Match { subject, arms } => {
            count_expr(arena, counts, *subject);
            for arm in arena.match_arms(*arms) {
                if let Some(guard) = arm.guard {
                    count_expr(arena, counts, guard);
                }
                count_block(arena, counts, &arm.body);
            }
        }
        StmtKind::Break | StmtKind::Continue => {}
        // Skip nested defs — they have their own use-count analysis
        StmtKind::FnDef(_)
        | StmtKind::ModelDef(_)
        | StmtKind::StructDef(_)
        | StmtKind::EnumDef(_) => {}
        // Skip imports
        StmtKind::Import(_) | StmtKind::FromImport(_) => {}
        // Decorated: count uses in the inner statement
        StmtKind::Decorated { stmt, .. } => count_stmt(arena, counts, *stmt),
        // Train/grad/quant/kernel/tokenizer/dataset/datatype/serve blocks:
        // conservatively skip — FBIP optimizations won't apply inside these.
        _ => {}
    }
}

fn count_block(arena: &AstArena, counts: &mut HashMap<Symbol, u32>, block: &Block) {
    for &stmt in arena.stmts(block.stmts) {
        count_stmt(arena, counts, stmt);
    }
}

fn count_expr(arena: &AstArena, counts: &mut HashMap<Symbol, u32>, expr: ExprId) {
    match arena.expr_kind(expr) {
        ExprKind::Ident(sym) => {
            *counts.entry(*sym).or_insert(0) += 1;
        }
        ExprKind::BinaryOp { left, right, .. } => {
            count_expr(arena, counts, *left);
            count_expr(arena, counts, *right);
        }
        ExprKind::UnaryOp { operand, .. } => count_expr(arena, counts, *operand),
        ExprKind::Pipe { left, right } => {
            count_expr(arena, counts, *left);
            count_expr(arena, counts, *right);
        }
        ExprKind::MemberAccess { object, .. } => count_expr(arena, counts, *object),
        ExprKind::Subscript { object, index } => {
            count_expr(arena, counts, *object);
            count_subscript(arena, counts, *index);
        }
        ExprKind::Call { callee, args } => {
            count_expr(arena, counts, *callee);
            for arg in arena.args(*args) {
                count_expr(arena, counts, arg.value);
            }
        }
        ExprKind::Lambda { body, .. } => count_expr(arena, counts, *body),
        ExprKind::ListComp {
            element,
            generators,
        } => {
            count_expr(arena, counts, *element);
            for generator in arena.comp_gens(*generators) {
                count_expr(arena, counts, generator.iterable);
                for &cond in arena.exprs(generator.conditions) {
                    count_expr(arena, counts, cond);
                }
            }
        }
        ExprKind::IfExpr {
            condition,
            then_expr,
            else_expr,
        } => {
            count_expr(arena, counts, *condition);
            count_expr(arena, counts, *then_expr);
            count_expr(arena, counts, *else_expr);
        }
        ExprKind::BlockExpr(block) => {
            count_block(arena, counts, block);
        }
        ExprKind::ListLiteral(elems) | ExprKind::TupleLiteral(elems) => {
            for &e in arena.exprs(*elems) {
                count_expr(arena, counts, e);
            }
        }
        ExprKind::DictLiteral(pairs) => {
            for &(k, v) in arena.pair_exprs(*pairs) {
                count_expr(arena, counts, k);
                count_expr(arena, counts, v);
            }
        }
        ExprKind::FString(parts) => {
            for part in arena.fstring_parts(*parts) {
                if let FStringPart::Expr(e) = part {
                    count_expr(arena, counts, *e);
                }
            }
        }
        // Literals and SelfRef don't reference bindings
        ExprKind::IntLiteral(_)
        | ExprKind::FloatLiteral(_)
        | ExprKind::StringLiteral(_)
        | ExprKind::BoolLiteral(_)
        | ExprKind::NoneLiteral
        | ExprKind::SelfRef => {}
        ExprKind::Range { start, end, .. } => {
            if let Some(e) = start {
                count_expr(arena, counts, *e);
            }
            if let Some(e) = end {
                count_expr(arena, counts, *e);
            }
        }
        ExprKind::Paren(e) | ExprKind::TryPropagate(e) => count_expr(arena, counts, *e),
        ExprKind::Catch { expr: inner, arms } => {
            count_expr(arena, counts, *inner);
            for arm in arena.catch_arms(*arms) {
                count_expr(arena, counts, arm.body);
            }
        }
        ExprKind::Coalesce { lhs, rhs } => {
            count_expr(arena, counts, *lhs);
            count_expr(arena, counts, *rhs);
        }
        ExprKind::Error => {}
    }
}

fn count_subscript(arena: &AstArena, counts: &mut HashMap<Symbol, u32>, sub: nsl_ast::SubscriptId) {
    match arena.subscript(sub) {
        SubscriptKind::Index(e) => count_expr(arena, counts, *e),
        SubscriptKind::Slice { lower, upper, step } => {
            if let Some(e) = lower {
                count_expr(arena, counts, *e);
            }
            if let Some(e) = upper {
                count_expr(arena, counts, *e);
            }
            if let Some(e) = step {
                count_expr(arena, counts, *e);
            }
        }
        SubscriptKind::MultiDim(parts) => {
            for &part in arena.subscript_slice(*parts) {
                count_subscript(arena, counts, part);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsl_errors::Span;
    fn make_sym(interner: &mut nsl_lexer::Interner, name: &str) -> Symbol {
        Symbol(interner.get_or_intern(name))
    }

    fn ident_expr(arena: &mut AstArena, s: Symbol) -> ExprId {
        arena.alloc_expr(ExprKind::Ident(s), Span::DUMMY)
    }

    fn expr_stmt(arena: &mut AstArena, e: ExprId) -> StmtId {
        arena.alloc_stmt(StmtKind::Expr(e), Span::DUMMY)
    }

    fn block(arena: &mut AstArena, stmts: Vec<StmtId>) -> Block {
        let slice = arena.alloc_stmts(stmts);
        Block {
            span: Span::DUMMY,
            stmts: slice,
        }
    }

    #[test]
    fn test_single_use() {
        let mut arena = AstArena::new();
        let mut interner = nsl_lexer::Interner::new();
        let x = make_sym(&mut interner, "x");
        let e = ident_expr(&mut arena, x);
        let s = expr_stmt(&mut arena, e);
        let body = block(&mut arena, vec![s]);
        let map = analyze_use_counts(&arena, &body);
        assert!(map.is_single_use(&x));
        assert_eq!(map.use_count(&x), 1);
    }

    #[test]
    fn test_multi_use() {
        let mut arena = AstArena::new();
        let mut interner = nsl_lexer::Interner::new();
        let x = make_sym(&mut interner, "x");
        let e1 = ident_expr(&mut arena, x);
        let s1 = expr_stmt(&mut arena, e1);
        let e2 = ident_expr(&mut arena, x);
        let s2 = expr_stmt(&mut arena, e2);
        let body = block(&mut arena, vec![s1, s2]);
        let map = analyze_use_counts(&arena, &body);
        assert!(!map.is_single_use(&x));
        assert_eq!(map.use_count(&x), 2);
    }

    #[test]
    fn test_unused() {
        let mut arena = AstArena::new();
        let mut interner = nsl_lexer::Interner::new();
        let x = make_sym(&mut interner, "x");
        let body = block(&mut arena, vec![]);
        let map = analyze_use_counts(&arena, &body);
        assert!(!map.is_single_use(&x));
        assert_eq!(map.use_count(&x), 0);
    }
}
