//! M38a: AST walker that drives the OwnershipChecker.
//!
//! Walks function bodies after type checking, registering tensor bindings
//! and tracking consumption. Produces diagnostics for use-after-move errors
//! and per-function ownership metadata for codegen.

use std::collections::HashMap;

use nsl_ast::expr::ExprKind;
use nsl_ast::pattern::PatternKind;
use nsl_ast::stmt::{Block, StmtKind};
use nsl_ast::decl::ModelMember;
use nsl_ast::{AstArena, ExprId, PatternId, StmtId, SubscriptId};
use nsl_errors::Diagnostic;
use nsl_lexer::Interner;

use crate::checker::TypeMap;
use crate::ownership::OwnershipChecker;
use crate::FunctionOwnershipInfo;

/// Walk a module's function definitions and run ownership analysis on each.
/// Returns ownership diagnostics and per-function metadata.
pub fn analyze_ownership(
    module: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    _scopes: &crate::ScopeMap,
) -> (Vec<Diagnostic>, HashMap<String, FunctionOwnershipInfo>) {
    let mut all_diagnostics = Vec::new();
    let mut ownership_info = HashMap::new();
    let arena = &module.arena;

    for &stmt in module.stmts() {
        walk_top_level_stmt(arena, stmt, interner, type_map, &mut all_diagnostics, &mut ownership_info);
    }

    (all_diagnostics, ownership_info)
}

fn walk_top_level_stmt(
    arena: &AstArena,
    stmt: StmtId,
    interner: &Interner,
    type_map: &TypeMap,
    diagnostics: &mut Vec<Diagnostic>,
    ownership_info: &mut HashMap<String, FunctionOwnershipInfo>,
) {
    match *arena.stmt_kind(stmt) {
        StmtKind::FnDef(ref fn_def) => {
            let fn_name = interner.resolve(fn_def.name.0)
                .unwrap_or("?")
                .to_string();

            let mut checker = OwnershipChecker::new(interner);
            let mut info = FunctionOwnershipInfo::default();

            // Register function parameters as tensor bindings
            for param in arena.params(fn_def.params) {
                if is_tensor_param(arena, param) {
                    // All tensor params are linear
                    checker.register_binding(param.name, param.span);
                    info.linear_params.push(param.name);
                }
            }

            // Walk function body
            walk_block(arena, &fn_def.body, &mut checker, type_map);

            // Finalize: check all owned tensors were consumed
            checker.check_unconsumed();

            diagnostics.append(&mut checker.diagnostics);
            ownership_info.insert(fn_name, info);
        }
        StmtKind::ModelDef(ref model_def) => {
            // Walk each method in the model
            for member in arena.model_members(model_def.members) {
                if let ModelMember::Method(ref method, _decorators) = *member {
                    let model_name = interner.resolve(model_def.name.0)
                        .unwrap_or("?")
                        .to_string();
                    let method_name = interner.resolve(method.name.0)
                        .unwrap_or("?")
                        .to_string();
                    let mangled = format!("__nsl_model_{model_name}_{method_name}");

                    let mut checker = OwnershipChecker::new(interner);
                    let mut info = FunctionOwnershipInfo::default();

                    // Register method parameters (skip self)
                    for param in arena.params(method.params) {
                        if is_tensor_param(arena, param) {
                            checker.register_binding(param.name, param.span);
                            info.linear_params.push(param.name);
                        }
                    }

                    walk_block(arena, &method.body, &mut checker, type_map);
                    checker.check_unconsumed();
                    diagnostics.append(&mut checker.diagnostics);
                    ownership_info.insert(mangled, info);
                }
            }
        }
        StmtKind::Decorated { stmt, .. } => {
            walk_top_level_stmt(arena, stmt, interner, type_map, diagnostics, ownership_info);
        }
        _ => {} // Skip non-function top-level items
    }
}

fn walk_block(arena: &AstArena, block: &Block, checker: &mut OwnershipChecker<'_>, type_map: &TypeMap) {
    for &stmt in arena.stmts(block.stmts) {
        walk_stmt(arena, stmt, checker, type_map);
    }
}

fn walk_stmt(arena: &AstArena, stmt: StmtId, checker: &mut OwnershipChecker<'_>, type_map: &TypeMap) {
    match *arena.stmt_kind(stmt) {
        StmtKind::VarDecl { pattern, value, .. } => {
            if let Some(expr) = value {
                walk_expr(arena, expr, checker, type_map);
            }
            register_pattern_bindings(arena, pattern, checker, type_map, value);
        }
        StmtKind::Assign { target, value, .. } => {
            walk_expr(arena, target, checker, type_map);
            walk_expr(arena, value, checker, type_map);
        }
        StmtKind::Expr(expr) => walk_expr(arena, expr, checker, type_map),
        StmtKind::Return(Some(expr)) => {
            walk_expr(arena, expr, checker, type_map);
        }
        StmtKind::Return(None) => {}
        StmtKind::If { condition, ref then_block, elif_clauses, ref else_block } => {
            walk_expr(arena, condition, checker, type_map);

            let before = checker.snapshot_all();
            let mut branch_states = Vec::new();

            walk_block(arena, then_block, checker, type_map);
            let after_then = checker.snapshot_all();
            checker.check_branch_local_unconsumed(&before, &after_then);
            branch_states.push(after_then.states.clone());

            checker.restore_all(before.clone());
            for &(cond, ref block) in arena.elifs(elif_clauses) {
                walk_expr(arena, cond, checker, type_map);
                walk_block(arena, block, checker, type_map);
                let after_elif = checker.snapshot_all();
                checker.check_branch_local_unconsumed(&before, &after_elif);
                branch_states.push(after_elif.states.clone());
                checker.restore_all(before.clone());
            }
            if let Some(block) = else_block {
                walk_block(arena, block, checker, type_map);
                let after_else = checker.snapshot_all();
                checker.check_branch_local_unconsumed(&before, &after_else);
                branch_states.push(after_else.states.clone());
            } else {
                branch_states.push(before.states.clone());
            }

            checker.restore_all(before.clone());

            checker.check_multi_branch_symmetry(
                &before.states,
                &branch_states,
                arena.expr_span(condition),
            );
        }
        StmtKind::While { condition, ref body, .. } => {
            walk_expr(arena, condition, checker, type_map);
            checker.enter_loop();
            walk_block(arena, body, checker, type_map);
            checker.exit_loop();
        }
        StmtKind::WhileLet { pattern, expr, ref body } => {
            walk_expr(arena, expr, checker, type_map);
            // The bound value has the same type as the expression
            register_pattern_bindings(arena, pattern, checker, type_map, Some(expr));
            checker.enter_loop();
            walk_block(arena, body, checker, type_map);
            checker.exit_loop();
        }
        StmtKind::For { pattern, iterable, ref body } => {
            walk_expr(arena, iterable, checker, type_map);
            let elem_ty = iter_element_type(type_map.get(&arena.expr_id(iterable)));
            register_pattern_bindings_with_type(arena, pattern, checker, &elem_ty);
            checker.enter_loop();
            walk_block(arena, body, checker, type_map);
            checker.exit_loop();
        }
        StmtKind::Match { subject, arms } => {
            walk_expr(arena, subject, checker, type_map);
            for arm in arena.match_arms(arms) {
                // Register match arm pattern bindings (subject's type)
                register_pattern_bindings(
                    arena, arm.pattern, checker, type_map, Some(subject),
                );
                if let Some(guard) = arm.guard {
                    walk_expr(arena, guard, checker, type_map);
                }
                walk_block(arena, &arm.body, checker, type_map);
            }
        }
        StmtKind::Break | StmtKind::Continue => {}
        StmtKind::Decorated { stmt, .. } => walk_stmt(arena, stmt, checker, type_map),
        _ => {}
    }
}

fn walk_expr(arena: &AstArena, expr: ExprId, checker: &mut OwnershipChecker<'_>, type_map: &TypeMap) {
    let span = arena.expr_span(expr);
    match *arena.expr_kind(expr) {
        ExprKind::Ident(sym) => {
            checker.consume(sym, span, "expression");
        }
        ExprKind::BinaryOp { left, right, .. } => {
            walk_expr(arena, left, checker, type_map);
            walk_expr(arena, right, checker, type_map);
        }
        ExprKind::UnaryOp { operand, .. } => walk_expr(arena, operand, checker, type_map),
        ExprKind::Pipe { left, right } => {
            walk_expr(arena, left, checker, type_map);
            walk_expr(arena, right, checker, type_map);
        }
        ExprKind::MemberAccess { object, .. } => walk_expr(arena, object, checker, type_map),
        ExprKind::Subscript { object, index } => {
            walk_expr(arena, object, checker, type_map);
            walk_subscript(arena, index, checker, type_map);
        }
        ExprKind::Call { callee, args } => {
            walk_expr(arena, callee, checker, type_map);
            for arg in arena.args(args) { walk_expr(arena, arg.value, checker, type_map); }
        }
        ExprKind::Lambda { body, .. } => walk_expr(arena, body, checker, type_map),
        ExprKind::BlockExpr(ref block) => walk_block(arena, block, checker, type_map),
        ExprKind::ListComp { element, generators } => {
            walk_expr(arena, element, checker, type_map);
            for generator in arena.comp_gens(generators) {
                walk_expr(arena, generator.iterable, checker, type_map);
                for &cond in arena.exprs(generator.conditions) { walk_expr(arena, cond, checker, type_map); }
            }
        }
        ExprKind::IfExpr { condition, then_expr, else_expr } => {
            walk_expr(arena, condition, checker, type_map);

            let before = checker.snapshot_all();
            walk_expr(arena, then_expr, checker, type_map);
            let after_then = checker.snapshot_all();
            checker.check_branch_local_unconsumed(&before, &after_then);

            checker.restore_all(before.clone());
            walk_expr(arena, else_expr, checker, type_map);
            let after_else = checker.snapshot_all();
            checker.check_branch_local_unconsumed(&before, &after_else);

            checker.restore_all(before.clone());

            checker.check_branch_symmetry(
                &before.states,
                &after_then.states,
                &after_else.states,
                span,
            );
        }
        ExprKind::ListLiteral(elems) | ExprKind::TupleLiteral(elems) => {
            for &e in arena.exprs(elems) { walk_expr(arena, e, checker, type_map); }
        }
        ExprKind::DictLiteral(pairs) => {
            for &(k, v) in arena.pair_exprs(pairs) {
                walk_expr(arena, k, checker, type_map);
                walk_expr(arena, v, checker, type_map);
            }
        }
        ExprKind::FString(parts) => {
            for part in arena.fstring_parts(parts) {
                if let nsl_ast::expr::FStringPart::Expr(e) = *part {
                    walk_expr(arena, e, checker, type_map);
                }
            }
        }
        ExprKind::Range { start, end, .. } => {
            if let Some(e) = start { walk_expr(arena, e, checker, type_map); }
            if let Some(e) = end { walk_expr(arena, e, checker, type_map); }
        }
        ExprKind::Paren(e) => walk_expr(arena, e, checker, type_map),
        _ => {} // Literals, SelfRef, Error
    }
}

fn walk_subscript(
    arena: &AstArena,
    index: SubscriptId,
    checker: &mut OwnershipChecker<'_>,
    type_map: &TypeMap,
) {
    match *arena.subscript(index) {
        nsl_ast::expr::SubscriptKind::Index(e) => walk_expr(arena, e, checker, type_map),
        nsl_ast::expr::SubscriptKind::Slice { lower, upper, step } => {
            if let Some(e) = lower { walk_expr(arena, e, checker, type_map); }
            if let Some(e) = upper { walk_expr(arena, e, checker, type_map); }
            if let Some(e) = step { walk_expr(arena, e, checker, type_map); }
        }
        nsl_ast::expr::SubscriptKind::MultiDim(dims) => {
            for &d in arena.subscript_slice(dims) { walk_subscript(arena, d, checker, type_map); }
        }
    }
}

fn register_pattern_bindings(
    arena: &AstArena,
    pattern: PatternId,
    checker: &mut OwnershipChecker<'_>,
    type_map: &TypeMap,
    value: Option<ExprId>,
) {
    let span = arena.pattern_span(pattern);
    match *arena.pattern_kind(pattern) {
        PatternKind::Ident(sym) => {
            let is_tensor = value
                .and_then(|expr| type_map.get(&arena.expr_id(expr)))
                .map(|ty| ty.is_tensor())
                .unwrap_or(false);
            if is_tensor {
                checker.register_binding(sym, span);
            }
        }
        PatternKind::Tuple(pats) | PatternKind::List(pats) => {
            for &p in arena.patterns(pats) {
                register_pattern_bindings(arena, p, checker, type_map, value);
            }
        }
        _ => {}
    }
}

/// Extract the element type from an iterable type.
fn iter_element_type(ty: Option<&crate::types::Type>) -> Option<crate::types::Type> {
    use crate::types::Type;
    match ty? {
        Type::List(elem) => Some(*elem.clone()),
        Type::Dict(key, _) => Some(*key.clone()),
        Type::Tuple(elems) => elems.first().cloned(),
        Type::Str => Some(Type::Str),
        _ => None,
    }
}

/// Register pattern bindings using a known element type instead of a value expression.
fn register_pattern_bindings_with_type(
    arena: &AstArena,
    pattern: PatternId,
    checker: &mut OwnershipChecker<'_>,
    elem_ty: &Option<crate::types::Type>,
) {
    let is_tensor = elem_ty.as_ref().map(|ty| ty.is_tensor()).unwrap_or(false);
    let span = arena.pattern_span(pattern);
    match *arena.pattern_kind(pattern) {
        PatternKind::Ident(sym) if is_tensor => {
            checker.register_binding(sym, span);
        }
        PatternKind::Tuple(pats) | PatternKind::List(pats) => {
            // For tuple destructuring in for-loops (e.g., `for (i, t) in enumerate(list):`),
            // each sub-pattern gets the same element type as a conservative approximation.
            for &p in arena.patterns(pats) {
                register_pattern_bindings_with_type(arena, p, checker, elem_ty);
            }
        }
        _ => {}
    }
}

/// Check if a function parameter is tensor-typed from its type annotation.
fn is_tensor_param(arena: &AstArena, param: &nsl_ast::decl::Param) -> bool {
    if let Some(ann) = param.type_ann {
        matches!(*arena.type_kind(ann), nsl_ast::types::TypeExprKind::Tensor { .. })
    } else {
        false
    }
}
