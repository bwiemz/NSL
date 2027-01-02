//! `nsl check --deterministic`: reports calls whose result can differ between
//! two runs of the same program.

use nsl_ast::expr::ExprKind;
use nsl_ast::stmt::{Block, StmtKind};
use nsl_ast::{AstArena, ExprId, StmtId};
use nsl_errors::Diagnostic;
use nsl_lexer::Interner;

/// Report every call in `module` that draws random numbers (an error) or adds
/// up floats in an order that varies (a warning: `nsl run --deterministic`
/// picks a kernel with a fixed order).
pub fn scan_module(module: &nsl_ast::Module, interner: &Interner) -> Vec<Diagnostic> {
    let mut scan = Scan { diagnostics: Vec::new(), arena: &module.arena };
    for &stmt in module.stmts() {
        scan.scan_stmt(stmt, interner);
    }
    scan.diagnostics
}

fn check_call(name: &str, span: nsl_errors::Span) -> Option<Diagnostic> {
    match name {
        "rand" | "randn" | "dropout" | "random_normal" | "random_uniform" => Some(
            Diagnostic::error(format!(
                "'{name}' draws random numbers; pass the random tensor in as an argument instead"
            ))
            .with_label(span, "non-deterministic call"),
        ),
        "reduce_sum" | "reduce_mean" | "scatter_add" | "embedding_backward" => Some(
            Diagnostic::warning(format!(
                "'{name}' uses GPU atomics — will auto-select deterministic kernel variant"
            ))
            .with_label(span, "auto-fixed"),
        ),
        _ => None,
    }
}

struct Scan<'a> {
    diagnostics: Vec<Diagnostic>,
    arena: &'a AstArena,
}

impl<'a> Scan<'a> {
    fn scan_stmt(&mut self, stmt: StmtId, interner: &Interner) {
        match *self.arena.stmt_kind(stmt) {
            StmtKind::FnDef(ref fndef) => {
                self.scan_block(&fndef.body, interner);
            }
            StmtKind::ModelDef(ref modeldef) => {
                for member in self.arena.model_members(modeldef.members) {
                    if let nsl_ast::decl::ModelMember::Method(ref fndef, _) = *member {
                        self.scan_block(&fndef.body, interner);
                    }
                }
            }
            StmtKind::VarDecl { value: Some(expr), .. }
            | StmtKind::Return(Some(expr))
            | StmtKind::Expr(expr) => {
                self.scan_expr(expr, interner);
            }
            StmtKind::If { condition, ref then_block, elif_clauses, ref else_block } => {
                self.scan_expr(condition, interner);
                self.scan_block(then_block, interner);
                for &(cond, ref body) in self.arena.elifs(elif_clauses) {
                    self.scan_expr(cond, interner);
                    self.scan_block(body, interner);
                }
                if let Some(eb) = else_block {
                    self.scan_block(eb, interner);
                }
            }
            StmtKind::For { iterable, ref body, .. } => {
                self.scan_expr(iterable, interner);
                self.scan_block(body, interner);
            }
            StmtKind::While { condition, ref body } => {
                self.scan_expr(condition, interner);
                self.scan_block(body, interner);
            }
            _ => {}
        }
    }

    fn scan_block(&mut self, block: &Block, interner: &Interner) {
        for &stmt in self.arena.stmts(block.stmts) {
            self.scan_stmt(stmt, interner);
        }
    }

    fn scan_expr(&mut self, expr: ExprId, interner: &Interner) {
        match *self.arena.expr_kind(expr) {
            ExprKind::Call { callee, args, .. } => {
                if let ExprKind::Ident(sym) = *self.arena.expr_kind(callee)
                    && let Some(name) = interner.resolve(sym.0)
                {
                    self.diagnostics.extend(check_call(name, self.arena.expr_span(expr)));
                }
                for arg in self.arena.args(args) {
                    self.scan_expr(arg.value, interner);
                }
            }
            ExprKind::BinaryOp { left, right, .. } => {
                self.scan_expr(left, interner);
                self.scan_expr(right, interner);
            }
            ExprKind::UnaryOp { operand, .. } => {
                self.scan_expr(operand, interner);
            }
            ExprKind::Pipe { left, right } => {
                self.scan_expr(left, interner);
                self.scan_expr(right, interner);
            }
            ExprKind::MemberAccess { object, .. } => {
                self.scan_expr(object, interner);
            }
            ExprKind::ListLiteral(exprs) | ExprKind::TupleLiteral(exprs) => {
                for &e in self.arena.exprs(exprs) {
                    self.scan_expr(e, interner);
                }
            }
            ExprKind::Subscript { object, .. } => {
                self.scan_expr(object, interner);
            }
            ExprKind::BlockExpr(ref block) => {
                self.scan_block(block, interner);
            }
            ExprKind::IfExpr { condition, then_expr, else_expr } => {
                self.scan_expr(condition, interner);
                self.scan_expr(then_expr, interner);
                self.scan_expr(else_expr, interner);
            }
            ExprKind::Lambda { body, .. } => {
                self.scan_expr(body, interner);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsl_errors::Level;

    #[test]
    fn calls_are_classified_by_name() {
        let level = |name| check_call(name, nsl_errors::Span::dummy()).map(|d| d.level);
        for name in ["rand", "randn", "dropout", "random_normal", "random_uniform"] {
            assert_eq!(level(name), Some(Level::Error), "{name}");
        }
        for name in ["reduce_sum", "reduce_mean", "scatter_add", "embedding_backward"] {
            assert_eq!(level(name), Some(Level::Warning), "{name}");
        }
        for name in ["matmul", "relu", "add"] {
            assert_eq!(level(name), None, "{name}");
        }
    }

    #[test]
    fn calls_are_found_inside_nested_code() {
        let mut interner = Interner::new();
        let src = "fn f(n: int) -> Tensor:\n    if n > 1:\n        return relu(randn([2]))\n    return zeros([2])\n";
        let (tokens, _) = nsl_lexer::tokenize(src, nsl_errors::FileId(0), &mut interner);
        let module = nsl_parser::parse(&tokens, &mut interner).module;
        assert_eq!(scan_module(&module, &interner).len(), 1);
    }
}
