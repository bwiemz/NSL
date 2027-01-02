//! M34: Context parallelism codegen — @context_parallel extraction.

use nsl_ast::arena::AstArena;
use nsl_ast::decl::Decorator;
use nsl_ast::expr::ExprKind;
use nsl_ast::Symbol;

#[derive(Debug, Clone)]
pub struct ContextParallelInfo {
    pub ring_size: usize,
}

pub fn extract_context_parallel_decorator<'a>(
    arena: &AstArena,
    decorators: &[Decorator],
    resolve_sym: &dyn Fn(Symbol) -> &'a str,
) -> Option<ContextParallelInfo> {
    for deco in decorators {
        let names = arena.symbols(deco.name);
        if names.len() == 1 && resolve_sym(names[0]) == "context_parallel" {
            let mut ring_size: usize = 0;
            if let Some(args) = deco.args {
                for arg in arena.args(args) {
                    if let Some(name_sym) = arg.name
                        && resolve_sym(name_sym) == "ring_size"
                        && let ExprKind::IntLiteral(v) = arena.expr_kind(arg.value)
                    {
                        // M34 v1: accept ring_size >= 1 (semantic
                        // identity for r=1). The semantic layer at
                        // crates/nsl-semantic/src/context_parallel.rs
                        // enforces >= 1 with a user-facing diagnostic;
                        // r=0 never reaches here.
                        if *v >= 1 {
                            ring_size = *v as usize;
                        }
                    }
                }
            }
            if ring_size > 0 {
                return Some(ContextParallelInfo { ring_size });
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_empty() {
        let arena = AstArena::new();
        assert!(extract_context_parallel_decorator(&arena, &[], &|_| "").is_none());
    }
}
