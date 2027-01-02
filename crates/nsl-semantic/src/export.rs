//! M62 `@export` decorator semantic validation.
//!
//! Enforces the C-ABI-compatible subset of NSL function signatures.
//! Errors here block codegen — `declaration.rs`'s `@export` branch
//! assumes signatures are already validated.

use std::collections::HashMap;

use nsl_ast::decl::{Decorator, FnDef, ModelMember, Param};
use nsl_ast::expr::ExprKind;
use nsl_ast::stmt::{Block, StmtKind};
use nsl_ast::types::TypeExprKind;
use nsl_ast::{AstArena, ExprId, Module, NodeId, StmtId, TypeExprId};
use nsl_errors::Diagnostic;
use nsl_lexer::Interner;

/// Maps each `self.<field>` expression NodeId (a `MemberAccess` on `SelfRef`) to
/// the declaration-order index of that field in the enclosing model's tensor-weight list.
///
/// Populated by `validate_exports`; consumed by M62 codegen to lower
/// `self.W` → `load(weight_ptrs + index * 8)`.
pub type WeightIndexMap = HashMap<NodeId, usize>;

/// Run `@export` validation over the top-level statements of a module.
///
/// Returns diagnostics that should be appended to the rest of the
/// analysis diagnostics, plus a `WeightIndexMap` side-table mapping each
/// resolved `self.<field>` expression to its tensor-weight index.
pub fn validate_exports(module: &Module, interner: &Interner) -> (Vec<Diagnostic>, WeightIndexMap) {
    let mut diagnostics = Vec::new();
    let mut weight_index_map = WeightIndexMap::new();
    let arena = &module.arena;
    for &stmt in module.stmts() {
        validate_stmt(arena, stmt, interner, &mut diagnostics);
        validate_model_method_exports(arena, stmt, interner, &mut diagnostics, &mut weight_index_map);
    }
    (diagnostics, weight_index_map)
}

/// Validate `@export` decorators on methods inside `model` blocks.
///
/// Rule 1 — method has `self` as first param: accepted, no error.
/// Rule 2 — method lacks `self`: error with a pointed diagnostic.
///
/// For methods with `self`, also walks the body and resolves every
/// `self.<field>` expression:
/// - Tensor fields → records the declaration-order index in `weight_index_map`.
/// - Non-tensor fields → emits an error diagnostic.
fn validate_model_method_exports(
    arena: &AstArena,
    stmt: StmtId,
    interner: &Interner,
    diagnostics: &mut Vec<Diagnostic>,
    weight_index_map: &mut WeightIndexMap,
) {
    let StmtKind::ModelDef(ref md) = *arena.stmt_kind(stmt) else {
        return;
    };

    // Build declaration-order tensor-weight field name list once per model.
    let weight_fields: Vec<&str> = arena
        .model_members(md.members)
        .iter()
        .filter_map(|m| {
            if let ModelMember::LayerDecl { name, type_ann, .. } = *m
                && is_tensor_type(arena, type_ann)
            {
                return Some(interner.resolve(name.0).unwrap_or(""));
            }
            None
        })
        .collect();

    // Also build a set of *all* field names (tensor + non-tensor) for error reporting.
    let all_fields: Vec<(&str, bool)> = arena
        .model_members(md.members)
        .iter()
        .filter_map(|m| {
            if let ModelMember::LayerDecl { name, type_ann, .. } = *m {
                let field_name = interner.resolve(name.0).unwrap_or("");
                Some((field_name, is_tensor_type(arena, type_ann)))
            } else {
                None
            }
        })
        .collect();

    for member in arena.model_members(md.members) {
        let ModelMember::Method(ref fn_def, decos) = *member else {
            continue;
        };

        let has_export = arena.decorators(decos).iter().any(|d| {
            let name_syms = arena.symbols(d.name);
            name_syms.len() == 1
                && interner.resolve(name_syms[0].0).unwrap_or("") == "export"
        });
        if !has_export {
            continue;
        }

        let method_name = interner.resolve(fn_def.name.0).unwrap_or("<unknown>").to_string();
        let has_self = arena
            .params(fn_def.params)
            .first()
            .map(|p| interner.resolve(p.name.0).unwrap_or("") == "self")
            .unwrap_or(false);

        if !has_self {
            diagnostics.push(
                Diagnostic::error(format!(
                    "@export model method '{method_name}' requires `self` as first parameter; \
                     for a standalone function export use a top-level `@export fn`"
                )),
            );
            continue;
        }

        // Walk the body; resolve self.<field> accesses.
        resolve_self_field_accesses(
            arena,
            &fn_def.body,
            interner,
            &weight_fields,
            &all_fields,
            diagnostics,
            weight_index_map,
        );
    }
}

/// Returns `true` if `type_ann` is a tensor-like type.
fn is_tensor_type(arena: &AstArena, type_ann: TypeExprId) -> bool {
    matches!(*arena.type_kind(type_ann), TypeExprKind::Tensor { .. })
}

/// Walk all expressions in `block`, find `self.<field>` MemberAccess nodes,
/// and either record their weight index or emit an error.
fn resolve_self_field_accesses(
    arena: &AstArena,
    block: &Block,
    interner: &Interner,
    weight_fields: &[&str],
    all_fields: &[(&str, bool)],
    diagnostics: &mut Vec<Diagnostic>,
    weight_index_map: &mut WeightIndexMap,
) {
    for &stmt in arena.stmts(block.stmts) {
        resolve_self_field_accesses_in_stmt(
            arena,
            stmt,
            interner,
            weight_fields,
            all_fields,
            diagnostics,
            weight_index_map,
        );
    }
}

fn resolve_self_field_accesses_in_stmt(
    arena: &AstArena,
    stmt: StmtId,
    interner: &Interner,
    weight_fields: &[&str],
    all_fields: &[(&str, bool)],
    diagnostics: &mut Vec<Diagnostic>,
    weight_index_map: &mut WeightIndexMap,
) {
    match *arena.stmt_kind(stmt) {
        StmtKind::Return(Some(e)) | StmtKind::Expr(e) => {
            resolve_self_field_accesses_in_expr(
                arena, e, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
        }
        StmtKind::VarDecl { value: Some(e), .. } => {
            resolve_self_field_accesses_in_expr(
                arena, e, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
        }
        StmtKind::Assign { target, value, .. } => {
            resolve_self_field_accesses_in_expr(
                arena, target, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
            resolve_self_field_accesses_in_expr(
                arena, value, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
        }
        StmtKind::If { condition, ref then_block, elif_clauses, ref else_block } => {
            resolve_self_field_accesses_in_expr(
                arena, condition, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
            resolve_self_field_accesses(
                arena, then_block, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
            for &(cond, ref blk) in arena.elifs(elif_clauses) {
                resolve_self_field_accesses_in_expr(
                    arena, cond, interner, weight_fields, all_fields, diagnostics, weight_index_map,
                );
                resolve_self_field_accesses(
                    arena, blk, interner, weight_fields, all_fields, diagnostics, weight_index_map,
                );
            }
            if let Some(eb) = else_block {
                resolve_self_field_accesses(
                    arena, eb, interner, weight_fields, all_fields, diagnostics, weight_index_map,
                );
            }
        }
        StmtKind::For { iterable, ref body, .. } => {
            resolve_self_field_accesses_in_expr(
                arena, iterable, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
            resolve_self_field_accesses(
                arena, body, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
        }
        StmtKind::While { condition, ref body } => {
            resolve_self_field_accesses_in_expr(
                arena, condition, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
            resolve_self_field_accesses(
                arena, body, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
        }
        StmtKind::WhileLet { expr, ref body, .. } => {
            resolve_self_field_accesses_in_expr(
                arena, expr, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
            resolve_self_field_accesses(
                arena, body, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
        }
        StmtKind::Decorated { stmt: inner, .. } => {
            resolve_self_field_accesses_in_stmt(
                arena, inner, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
        }
        _ => {}
    }
}

fn resolve_self_field_accesses_in_expr(
    arena: &AstArena,
    expr: ExprId,
    interner: &Interner,
    weight_fields: &[&str],
    all_fields: &[(&str, bool)],
    diagnostics: &mut Vec<Diagnostic>,
    weight_index_map: &mut WeightIndexMap,
) {
    match *arena.expr_kind(expr) {
        ExprKind::MemberAccess { object, member } => {
            if matches!(*arena.expr_kind(object), ExprKind::SelfRef) {
                let field_name = interner.resolve(member.0).unwrap_or("");
                if let Some(idx) = weight_fields.iter().position(|&f| f == field_name) {
                    weight_index_map.insert(arena.expr_id(expr), idx);
                } else {
                    // Check if it's a known non-tensor field or entirely unknown.
                    let is_non_tensor_field = all_fields.iter().any(|&(f, _)| f == field_name);
                    if is_non_tensor_field {
                        diagnostics.push(Diagnostic::error(format!(
                            "@export method references `self.{field_name}` but it is not a weight tensor"
                        )));
                    }
                    // If the field isn't in all_fields at all (e.g. dynamic), we silently skip —
                    // the type checker will catch undefined fields separately.
                }
            } else {
                // Recurse into the object (chained access).
                resolve_self_field_accesses_in_expr(
                    arena, object, interner, weight_fields, all_fields, diagnostics, weight_index_map,
                );
            }
        }
        ExprKind::BinaryOp { left, right, .. } => {
            resolve_self_field_accesses_in_expr(
                arena, left, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
            resolve_self_field_accesses_in_expr(
                arena, right, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
        }
        ExprKind::UnaryOp { operand, .. } | ExprKind::Paren(operand) => {
            resolve_self_field_accesses_in_expr(
                arena, operand, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
        }
        ExprKind::Pipe { left, right } => {
            resolve_self_field_accesses_in_expr(
                arena, left, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
            resolve_self_field_accesses_in_expr(
                arena, right, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
        }
        ExprKind::Call { callee, args } => {
            resolve_self_field_accesses_in_expr(
                arena, callee, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
            for arg in arena.args(args) {
                resolve_self_field_accesses_in_expr(
                    arena, arg.value, interner, weight_fields, all_fields, diagnostics, weight_index_map,
                );
            }
        }
        ExprKind::Subscript { object, index } => {
            resolve_self_field_accesses_in_expr(
                arena, object, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
            resolve_self_field_accesses_in_subscript(
                arena, index, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
        }
        ExprKind::ListLiteral(exprs) | ExprKind::TupleLiteral(exprs) => {
            for &e in arena.exprs(exprs) {
                resolve_self_field_accesses_in_expr(
                    arena, e, interner, weight_fields, all_fields, diagnostics, weight_index_map,
                );
            }
        }
        ExprKind::DictLiteral(pairs) => {
            for &(k, v) in arena.pair_exprs(pairs) {
                resolve_self_field_accesses_in_expr(
                    arena, k, interner, weight_fields, all_fields, diagnostics, weight_index_map,
                );
                resolve_self_field_accesses_in_expr(
                    arena, v, interner, weight_fields, all_fields, diagnostics, weight_index_map,
                );
            }
        }
        ExprKind::IfExpr { condition, then_expr, else_expr } => {
            resolve_self_field_accesses_in_expr(
                arena, condition, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
            resolve_self_field_accesses_in_expr(
                arena, then_expr, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
            resolve_self_field_accesses_in_expr(
                arena, else_expr, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
        }
        ExprKind::BlockExpr(ref block) => {
            resolve_self_field_accesses(
                arena, block, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
        }
        ExprKind::FString(parts) => {
            for part in arena.fstring_parts(parts) {
                if let nsl_ast::expr::FStringPart::Expr(e) = *part {
                    resolve_self_field_accesses_in_expr(
                        arena, e, interner, weight_fields, all_fields, diagnostics, weight_index_map,
                    );
                }
            }
        }
        ExprKind::Lambda { body, .. } => {
            resolve_self_field_accesses_in_expr(
                arena, body, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
        }
        ExprKind::ListComp { element, generators } => {
            resolve_self_field_accesses_in_expr(
                arena, element, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
            for generator in arena.comp_gens(generators) {
                resolve_self_field_accesses_in_expr(
                    arena, generator.iterable, interner, weight_fields, all_fields, diagnostics, weight_index_map,
                );
                for &cond in arena.exprs(generator.conditions) {
                    resolve_self_field_accesses_in_expr(
                        arena, cond, interner, weight_fields, all_fields, diagnostics, weight_index_map,
                    );
                }
            }
        }
        ExprKind::Range { start, end, .. } => {
            if let Some(e) = start {
                resolve_self_field_accesses_in_expr(
                    arena, e, interner, weight_fields, all_fields, diagnostics, weight_index_map,
                );
            }
            if let Some(e) = end {
                resolve_self_field_accesses_in_expr(
                    arena, e, interner, weight_fields, all_fields, diagnostics, weight_index_map,
                );
            }
        }
        ExprKind::TryPropagate(inner) => {
            resolve_self_field_accesses_in_expr(
                arena, inner, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
        }
        ExprKind::Coalesce { lhs, rhs } => {
            resolve_self_field_accesses_in_expr(
                arena, lhs, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
            resolve_self_field_accesses_in_expr(
                arena, rhs, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
        }
        ExprKind::Catch { expr: inner, arms } => {
            resolve_self_field_accesses_in_expr(
                arena, inner, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
            for arm in arena.catch_arms(arms) {
                resolve_self_field_accesses_in_expr(
                    arena, arm.body, interner, weight_fields, all_fields, diagnostics, weight_index_map,
                );
            }
        }
        // Leaf nodes — no sub-expressions.
        ExprKind::Ident(_)
        | ExprKind::SelfRef
        | ExprKind::IntLiteral(_)
        | ExprKind::FloatLiteral(_)
        | ExprKind::StringLiteral(_)
        | ExprKind::BoolLiteral(_)
        | ExprKind::NoneLiteral
        | ExprKind::Error => {}
    }
}

fn resolve_self_field_accesses_in_subscript(
    arena: &AstArena,
    index: nsl_ast::SubscriptId,
    interner: &Interner,
    weight_fields: &[&str],
    all_fields: &[(&str, bool)],
    diagnostics: &mut Vec<Diagnostic>,
    weight_index_map: &mut WeightIndexMap,
) {
    match *arena.subscript(index) {
        nsl_ast::expr::SubscriptKind::Index(e) => {
            resolve_self_field_accesses_in_expr(
                arena, e, interner, weight_fields, all_fields, diagnostics, weight_index_map,
            );
        }
        nsl_ast::expr::SubscriptKind::Slice { lower, upper, step } => {
            for e in [lower, upper, step].into_iter().flatten() {
                resolve_self_field_accesses_in_expr(
                    arena, e, interner, weight_fields, all_fields, diagnostics, weight_index_map,
                );
            }
        }
        nsl_ast::expr::SubscriptKind::MultiDim(dims) => {
            for &d in arena.subscript_slice(dims) {
                resolve_self_field_accesses_in_subscript(
                    arena, d, interner, weight_fields, all_fields, diagnostics, weight_index_map,
                );
            }
        }
    }
}

fn validate_stmt(arena: &AstArena, stmt: StmtId, interner: &Interner, diagnostics: &mut Vec<Diagnostic>) {
    let StmtKind::Decorated { decorators, stmt: inner } = *arena.stmt_kind(stmt) else {
        return;
    };

    let export_occurrences: Vec<&Decorator> = arena
        .decorators(decorators)
        .iter()
        .filter(|d| {
            let syms = arena.symbols(d.name);
            syms.len() == 1 && interner.resolve(syms[0].0).unwrap_or("") == "export"
        })
        .collect();

    if export_occurrences.is_empty() {
        return;
    }

    // Duplicate @export
    if export_occurrences.len() > 1 {
        diagnostics.push(
            Diagnostic::error(format!(
                "@export decorator appears multiple times on '{}'",
                describe_stmt(arena, inner, interner)
            ))
            .with_label(export_occurrences[1].span, "duplicate @export"),
        );
    }

    // Validate kwargs on the first occurrence
    validate_export_args(arena, export_occurrences[0], interner, diagnostics);

    // Must decorate a FnDef
    let StmtKind::FnDef(ref fn_def) = *arena.stmt_kind(inner) else {
        diagnostics.push(
            Diagnostic::error("@export can only be applied to functions".to_string())
                .with_label(export_occurrences[0].span, "not a function"),
        );
        return;
    };

    // Top-level @export fn — never a model method.
    validate_fn_signature(arena, fn_def, interner, diagnostics);
}

fn validate_export_args(
    arena: &AstArena,
    d: &Decorator,
    interner: &Interner,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let Some(args) = d.args else {
        return; // bare @export is fine
    };

    for arg in arena.args(args) {
        match arg.name {
            None => {
                diagnostics.push(
                    Diagnostic::error(
                        "@export takes only a 'name=...' keyword argument; no positional arguments"
                            .to_string(),
                    )
                    .with_label(arg.span, "positional argument not allowed"),
                );
            }
            Some(sym) => {
                let kw = interner.resolve(sym.0).unwrap_or("").to_string();
                if kw != "name" {
                    diagnostics.push(
                        Diagnostic::error(format!(
                            "@export takes only a 'name' keyword argument; got '{kw}'"
                        ))
                        .with_label(arg.span, "unknown keyword argument"),
                    );
                    continue;
                }
                match *arena.expr_kind(arg.value) {
                    ExprKind::StringLiteral(str_id) => {
                        let s = arena.str(str_id);
                        if s.is_empty() {
                            diagnostics.push(
                                Diagnostic::error(
                                    "@export(name=\"...\") cannot be empty".to_string(),
                                )
                                .with_label(arena.expr_span(arg.value), "empty name"),
                            );
                        } else if !is_valid_c_identifier(s) {
                            diagnostics.push(
                                Diagnostic::error(format!(
                                    "@export(name=\"{s}\") must be a valid C identifier: \
                                     letters, digits, underscore; cannot start with digit"
                                ))
                                .with_label(arena.expr_span(arg.value), "invalid C identifier"),
                            );
                        }
                    }
                    _ => {
                        diagnostics.push(
                            Diagnostic::error(
                                "@export(name=...) must be a string literal".to_string(),
                            )
                            .with_label(arena.expr_span(arg.value), "expected string literal"),
                        );
                    }
                }
            }
        }
    }
}

fn validate_fn_signature(
    arena: &AstArena,
    fn_def: &FnDef,
    interner: &Interner,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for param in arena.params(fn_def.params) {
        validate_param(arena, param, interner, diagnostics);
    }

    if let Some(ret_ty) = fn_def.return_type
        && let Some(dtype) = tensor_dtype_without_c_tag(arena, ret_ty, interner)
    {
        diagnostics.push(
            Diagnostic::error(no_c_tag_message("the return value", &dtype))
                .with_label(arena.type_span(ret_ty), "no C API dtype tag"),
        );
    }
    if let Some(ret_ty) = fn_def.return_type
        && !is_c_abi_compatible(arena, ret_ty, interner)
    {
        diagnostics.push(
            Diagnostic::error(
                format!(
                    "@export function must return a tensor, a tuple of those, or one \
                         of the C-ABI scalars {} (other scalar spellings lower \
                         inconsistently across the header, the wrapper and the function \
                         body — see C_ABI_SCALARS)",
                    C_ABI_SCALARS.join("/")
                ),
            )
            .with_label(arena.type_span(ret_ty), "non-ABI return type"),
        );
    }

    // Warn if the body references model weights — these are silently absent
    // at C-ABI call time because @export functions use compile-time-baked weights.
    check_no_model_weight_access(arena, fn_def, interner, diagnostics);
}

fn validate_param(arena: &AstArena, param: &Param, interner: &Interner, diagnostics: &mut Vec<Diagnostic>) {
    let Some(type_ann) = param.type_ann else {
        diagnostics.push(
            Diagnostic::error(format!(
                "@export function parameter '{}' must have an explicit type",
                interner.resolve(param.name.0).unwrap_or("<unknown>")
            ))
            .with_label(param.span, "missing type annotation"),
        );
        return;
    };
    let ty_span = arena.type_span(type_ann);

    if is_closure_type(arena, type_ann) {
        diagnostics.push(
            Diagnostic::error(
                "@export function cannot take closure parameters — \
                 closures cannot cross the C ABI"
                    .to_string(),
            )
            .with_label(ty_span, "closure type"),
        );
    } else if let Some(dtype) = tensor_dtype_without_c_tag(arena, type_ann, interner) {
        let what = format!("parameter '{}'", interner.resolve(param.name.0).unwrap_or("<unknown>"));
        diagnostics.push(
            Diagnostic::error(no_c_tag_message(&what, &dtype))
                .with_label(ty_span, "no C API dtype tag"),
        );
    } else if !is_c_abi_compatible(arena, type_ann, interner) {
        diagnostics.push(
            Diagnostic::error(format!(
                "@export function parameter '{}' must be a tensor, a tuple of those, \
                 or one of the C-ABI scalars {}",
                interner.resolve(param.name.0).unwrap_or("<unknown>"),
                C_ABI_SCALARS.join("/")
            ))
            .with_label(ty_span, "non-ABI parameter type"),
        );
    }
}

/// Warn when an `@export` function body accesses fields on model-typed parameters.
///
/// C-ABI wrappers do not load weights at runtime — they use compile-time-baked
/// weights instead.  A field access like `net.W` inside an `@export` function
/// silently does the wrong thing at the call site.  This is a syntactic heuristic
/// (§5 CAUTION): a parameter is considered model-typed if it has a `Named` type
/// annotation that does not resolve to a primitive scalar.  `self` (rendered as
/// `ExprKind::SelfRef`) is always treated as model-typed.
fn check_no_model_weight_access(
    arena: &AstArena,
    fn_def: &FnDef,
    interner: &Interner,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let fn_name = interner.resolve(fn_def.name.0).unwrap_or("<unknown>");

    // Build the set of "suspect" parameter names: self + Named-typed params.
    let mut suspect_syms: std::collections::HashSet<nsl_ast::Symbol> =
        std::collections::HashSet::new();
    let mut has_self_param = false;

    for param in arena.params(fn_def.params) {
        let param_name = interner.resolve(param.name.0).unwrap_or("");
        if param_name == "self" {
            has_self_param = true;
            suspect_syms.insert(param.name);
        } else if let Some(ty) = param.type_ann
            && is_model_typed(arena, ty, interner)
        {
            suspect_syms.insert(param.name);
        }
    }

    if suspect_syms.is_empty() && !has_self_param {
        return;
    }

    // Walk every expression in the function body looking for MemberAccess on a
    // suspect receiver.
    let found = find_weight_access_in_block(arena, &fn_def.body, &suspect_syms, has_self_param);
    if let Some(span) = found {
        diagnostics.push(
            Diagnostic::warning(format!(
                "@export function '{}' accesses model weights via field access — \
                 C-ABI wrappers do not load weights at runtime; \
                 weight values are baked at compile time",
                fn_name
            ))
            .with_label(span, "model-weight reference"),
        );
    }
}

/// Returns `true` if `ty` is a user-defined named type (not a primitive scalar).
fn is_model_typed(arena: &AstArena, ty: TypeExprId, interner: &Interner) -> bool {
    if let TypeExprKind::Named(sym) = *arena.type_kind(ty) {
        let name = interner.resolve(sym.0).unwrap_or("");
        !matches!(
            name,
            "f32" | "f64" | "f16" | "bf16" | "fp32" | "fp64" | "fp16"
                | "i8" | "i16" | "i32" | "i64"
                | "u8" | "u16" | "u32" | "u64"
                | "int" | "long" | "bool"
                | "float" | "double"
                | "str" | "string"
        )
    } else {
        false
    }
}

/// Search a `Block` for the first `MemberAccess` whose object is a suspect
/// identifier.  Returns the span of the offending expression.
fn find_weight_access_in_block(
    arena: &AstArena,
    block: &Block,
    suspects: &std::collections::HashSet<nsl_ast::Symbol>,
    has_self_param: bool,
) -> Option<nsl_ast::Span> {
    for &stmt in arena.stmts(block.stmts) {
        if let Some(span) = find_weight_access_in_stmt(arena, stmt, suspects, has_self_param) {
            return Some(span);
        }
    }
    None
}

fn find_weight_access_in_stmt(
    arena: &AstArena,
    stmt: StmtId,
    suspects: &std::collections::HashSet<nsl_ast::Symbol>,
    has_self_param: bool,
) -> Option<nsl_ast::Span> {
    match *arena.stmt_kind(stmt) {
        StmtKind::Return(Some(expr)) | StmtKind::Expr(expr) => {
            find_weight_access_in_expr(arena, expr, suspects, has_self_param)
        }
        StmtKind::VarDecl { value: Some(expr), .. } => {
            find_weight_access_in_expr(arena, expr, suspects, has_self_param)
        }
        StmtKind::Assign { target, value, .. } => {
            find_weight_access_in_expr(arena, target, suspects, has_self_param)
                .or_else(|| find_weight_access_in_expr(arena, value, suspects, has_self_param))
        }
        StmtKind::If { condition, ref then_block, elif_clauses, ref else_block } => {
            find_weight_access_in_expr(arena, condition, suspects, has_self_param)
                .or_else(|| find_weight_access_in_block(arena, then_block, suspects, has_self_param))
                .or_else(|| {
                    for &(cond, ref blk) in arena.elifs(elif_clauses) {
                        if let Some(s) = find_weight_access_in_expr(arena, cond, suspects, has_self_param)
                            .or_else(|| find_weight_access_in_block(arena, blk, suspects, has_self_param))
                        {
                            return Some(s);
                        }
                    }
                    None
                })
                .or_else(|| {
                    else_block
                        .as_ref()
                        .and_then(|b| find_weight_access_in_block(arena, b, suspects, has_self_param))
                })
        }
        StmtKind::For { iterable, ref body, .. } => {
            find_weight_access_in_expr(arena, iterable, suspects, has_self_param)
                .or_else(|| find_weight_access_in_block(arena, body, suspects, has_self_param))
        }
        StmtKind::While { condition, ref body } => {
            find_weight_access_in_expr(arena, condition, suspects, has_self_param)
                .or_else(|| find_weight_access_in_block(arena, body, suspects, has_self_param))
        }
        StmtKind::WhileLet { expr, ref body, .. } => {
            find_weight_access_in_expr(arena, expr, suspects, has_self_param)
                .or_else(|| find_weight_access_in_block(arena, body, suspects, has_self_param))
        }
        StmtKind::Decorated { stmt: inner, .. } => {
            find_weight_access_in_stmt(arena, inner, suspects, has_self_param)
        }
        _ => None,
    }
}

fn find_weight_access_in_expr(
    arena: &AstArena,
    expr: ExprId,
    suspects: &std::collections::HashSet<nsl_ast::Symbol>,
    has_self_param: bool,
) -> Option<nsl_ast::Span> {
    let span = arena.expr_span(expr);
    match *arena.expr_kind(expr) {
        ExprKind::MemberAccess { object, .. } => {
            // Check if receiver is a suspect.
            let receiver_is_suspect = match *arena.expr_kind(object) {
                ExprKind::SelfRef => has_self_param,
                ExprKind::Ident(ref sym) => suspects.contains(sym),
                _ => false,
            };
            if receiver_is_suspect {
                return Some(span);
            }
            // Recurse into the object in case it's a chained access.
            find_weight_access_in_expr(arena, object, suspects, has_self_param)
        }
        ExprKind::BinaryOp { left, right, .. } => {
            find_weight_access_in_expr(arena, left, suspects, has_self_param)
                .or_else(|| find_weight_access_in_expr(arena, right, suspects, has_self_param))
        }
        ExprKind::UnaryOp { operand, .. } | ExprKind::Paren(operand) => {
            find_weight_access_in_expr(arena, operand, suspects, has_self_param)
        }
        ExprKind::Pipe { left, right } => {
            find_weight_access_in_expr(arena, left, suspects, has_self_param)
                .or_else(|| find_weight_access_in_expr(arena, right, suspects, has_self_param))
        }
        ExprKind::Call { callee, args } => {
            find_weight_access_in_expr(arena, callee, suspects, has_self_param).or_else(|| {
                for arg in arena.args(args) {
                    if let Some(s) =
                        find_weight_access_in_expr(arena, arg.value, suspects, has_self_param)
                    {
                        return Some(s);
                    }
                }
                None
            })
        }
        ExprKind::Subscript { object, index } => {
            find_weight_access_in_expr(arena, object, suspects, has_self_param).or_else(|| {
                find_weight_access_in_subscript(arena, index, suspects, has_self_param)
            })
        }
        ExprKind::ListLiteral(exprs) | ExprKind::TupleLiteral(exprs) => {
            for &e in arena.exprs(exprs) {
                if let Some(s) = find_weight_access_in_expr(arena, e, suspects, has_self_param) {
                    return Some(s);
                }
            }
            None
        }
        ExprKind::DictLiteral(pairs) => {
            for &(k, v) in arena.pair_exprs(pairs) {
                if let Some(s) = find_weight_access_in_expr(arena, k, suspects, has_self_param)
                    .or_else(|| find_weight_access_in_expr(arena, v, suspects, has_self_param))
                {
                    return Some(s);
                }
            }
            None
        }
        ExprKind::IfExpr { condition, then_expr, else_expr } => {
            find_weight_access_in_expr(arena, condition, suspects, has_self_param)
                .or_else(|| find_weight_access_in_expr(arena, then_expr, suspects, has_self_param))
                .or_else(|| find_weight_access_in_expr(arena, else_expr, suspects, has_self_param))
        }
        ExprKind::BlockExpr(ref block) => {
            find_weight_access_in_block(arena, block, suspects, has_self_param)
        }
        ExprKind::FString(parts) => {
            for part in arena.fstring_parts(parts) {
                if let nsl_ast::expr::FStringPart::Expr(e) = *part
                    && let Some(s) = find_weight_access_in_expr(arena, e, suspects, has_self_param)
                {
                    return Some(s);
                }
            }
            None
        }
        ExprKind::Lambda { body, .. } => {
            find_weight_access_in_expr(arena, body, suspects, has_self_param)
        }
        ExprKind::ListComp { element, generators } => {
            find_weight_access_in_expr(arena, element, suspects, has_self_param).or_else(|| {
                for generator in arena.comp_gens(generators) {
                    if let Some(s) =
                        find_weight_access_in_expr(arena, generator.iterable, suspects, has_self_param)
                    {
                        return Some(s);
                    }
                    for &cond in arena.exprs(generator.conditions) {
                        if let Some(s) =
                            find_weight_access_in_expr(arena, cond, suspects, has_self_param)
                        {
                            return Some(s);
                        }
                    }
                }
                None
            })
        }
        ExprKind::Range { start, end, .. } => {
            start
                .and_then(|e| find_weight_access_in_expr(arena, e, suspects, has_self_param))
                .or_else(|| {
                    end.and_then(|e| find_weight_access_in_expr(arena, e, suspects, has_self_param))
                })
        }
        ExprKind::TryPropagate(inner) => {
            find_weight_access_in_expr(arena, inner, suspects, has_self_param)
        }
        ExprKind::Coalesce { lhs, rhs } => {
            find_weight_access_in_expr(arena, lhs, suspects, has_self_param)
                .or_else(|| find_weight_access_in_expr(arena, rhs, suspects, has_self_param))
        }
        ExprKind::Catch { expr: inner, arms } => {
            find_weight_access_in_expr(arena, inner, suspects, has_self_param).or_else(|| {
                arena
                    .catch_arms(arms)
                    .iter()
                    .find_map(|arm| find_weight_access_in_expr(arena, arm.body, suspects, has_self_param))
            })
        }
        // Leaf nodes — no sub-expressions.
        ExprKind::Ident(_)
        | ExprKind::SelfRef
        | ExprKind::IntLiteral(_)
        | ExprKind::FloatLiteral(_)
        | ExprKind::StringLiteral(_)
        | ExprKind::BoolLiteral(_)
        | ExprKind::NoneLiteral
        | ExprKind::Error => None,
    }
}

fn find_weight_access_in_subscript(
    arena: &AstArena,
    index: nsl_ast::SubscriptId,
    suspects: &std::collections::HashSet<nsl_ast::Symbol>,
    has_self_param: bool,
) -> Option<nsl_ast::Span> {
    match *arena.subscript(index) {
        nsl_ast::expr::SubscriptKind::Index(e) => {
            find_weight_access_in_expr(arena, e, suspects, has_self_param)
        }
        nsl_ast::expr::SubscriptKind::Slice { lower, upper, step } => lower
            .and_then(|e| find_weight_access_in_expr(arena, e, suspects, has_self_param))
            .or_else(|| {
                upper
                    .and_then(|e| find_weight_access_in_expr(arena, e, suspects, has_self_param))
            })
            .or_else(|| {
                step.and_then(|e| find_weight_access_in_expr(arena, e, suspects, has_self_param))
            }),
        nsl_ast::expr::SubscriptKind::MultiDim(dims) => {
            for &d in arena.subscript_slice(dims) {
                if let Some(s) = find_weight_access_in_subscript(arena, d, suspects, has_self_param) {
                    return Some(s);
                }
            }
            None
        }
    }
}

fn is_closure_type(arena: &AstArena, ty: TypeExprId) -> bool {
    matches!(*arena.type_kind(ty), TypeExprKind::Function { .. })
}

/// Scalar type spellings an `@export` signature may use.
///
/// The admitted set is exactly those whose THREE independent lowerings agree:
///
/// | spelling | header (`c_header::lower_dtype_name`) | wrapper slot (`c_wrapper::cranelift_type_for_scalar`) | impl slot (`Compiler::resolve_type_name_to_cl`) |
/// |---|---|---|---|
/// | `f32` / `f64` / `i32` / `int32` / `i64` / `int64` / `long` | exact | same | same |
/// | `u8` / `u16` / `u32` / `u64` | widened to the 64-bit slot | I64 | I64 (fall-through) |
///
/// Every other previously-admitted spelling disagreed with itself, and the
/// disagreement is not cosmetic:
///
/// * `bool`, `i8`, `i16` — wrapper slot I64, impl slot I8/I8/I16. As a
///   PARAMETER the wrapper hands a 64-bit value to a call expecting a narrow
///   one; as a RETURN the impl stores 1-2 bytes through a pointer the header
///   declares wider, so the host reads uninitialized bytes.
/// * `f16` / `fp16` / `bf16` — impl slot F32, wrapper slot I64: an integer
///   register where a float is expected, which is a different register CLASS,
///   not just a width.
/// * `int` — header lowers it to I32, the impl to I64.
/// * `float` — header F32, impl F64. `double` — header F64, impl I64.
/// * `fp32` / `fp64` — the impl's mapping does not know these spellings and
///   falls through to I64.
///
/// Refusing is the honest option: none of these could have worked, no in-tree
/// program uses one, and the alternative is a header that describes a call
/// nobody can make correctly. Widening the three lowerings into agreement is a
/// real feature, not a bug fix, and needs its own change.
const C_ABI_SCALARS: &[&str] = &[
    "f32", "f64", "i32", "int32", "i64", "int64", "long", "u8", "u16", "u32", "u64",
];

/// Tensor dtype spellings an `@export` signature may use: those whose
/// header lowering (`c_header::lower_dtype_name`) names a dtype the C API
/// has a tag for (0=f64, 1=f32, 2=f16, 3=bf16, 4=int8, 9=int32). The wrapper
/// holds every descriptor to that tag (C5 step 6), so a spelling without one
/// -- int64, uint8, bool, fp8, or a misspelling the header used to
/// lower to f32 -- declares a tensor no caller can pass.
const C_ABI_TENSOR_DTYPES: &[&str] = &[
    "f32", "fp32", "float", "float32", "f64", "fp64", "double", "float64", "f16", "fp16", "half",
    "float16", "bf16", "bfloat16", "i8", "int8", "i32", "int32",
];

/// The first tensor dtype in `ty` (through tuples) with no C API tag.
fn tensor_dtype_without_c_tag(arena: &AstArena, ty: TypeExprId, interner: &Interner) -> Option<String> {
    match *arena.type_kind(ty) {
        TypeExprKind::Tensor { dtype, .. } => {
            let name = interner.resolve(dtype.0).unwrap_or("");
            (!C_ABI_TENSOR_DTYPES.contains(&name)).then(|| name.to_string())
        }
        TypeExprKind::Tuple(elems) => arena
            .types(elems)
            .iter()
            .find_map(|&e| tensor_dtype_without_c_tag(arena, e, interner)),
        _ => None,
    }
}

fn no_c_tag_message(what: &str, dtype: &str) -> String {
    format!(
        "@export: {what} is a `{dtype}` tensor, which has no C API dtype tag; an exported \
         tensor must be f64, f32, f16, bf16, int8 or int32"
    )
}

fn is_c_abi_compatible(arena: &AstArena, ty: TypeExprId, interner: &Interner) -> bool {
    match *arena.type_kind(ty) {
        TypeExprKind::Tensor { .. } => true,
        TypeExprKind::Named(sym) => {
            let name = interner.resolve(sym.0).unwrap_or("");
            matches!(name, n if C_ABI_SCALARS.contains(&n))
        }
        TypeExprKind::Tuple(elems) => arena
            .types(elems)
            .iter()
            .all(|&e| is_c_abi_compatible(arena, e, interner)),
        _ => false,
    }
}

fn is_valid_c_identifier(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn describe_stmt(arena: &AstArena, stmt: StmtId, interner: &Interner) -> String {
    match *arena.stmt_kind(stmt) {
        StmtKind::FnDef(ref fd) => interner
            .resolve(fd.name.0)
            .unwrap_or("<unknown>")
            .to_string(),
        _ => "<non-fn>".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsl_errors::FileId;

    fn parse_and_validate(src: &str) -> Vec<Diagnostic> {
        let (diags, _) = parse_and_validate_full(src);
        diags
    }

    fn parse_and_validate_full(src: &str) -> (Vec<Diagnostic>, WeightIndexMap) {
        let mut interner: Interner = Interner::new();
        let (tokens, lex_diags) = nsl_lexer::tokenize(src, FileId(0), &mut interner);
        assert!(
            lex_diags.is_empty(),
            "lex errors in fixture: {:?}",
            lex_diags
        );
        let parse_result = nsl_parser::parse(&tokens, &mut interner);
        assert!(
            parse_result.diagnostics.is_empty(),
            "parse errors in fixture: {:?}",
            parse_result.diagnostics
        );
        validate_exports(&parse_result.module, &interner)
    }

    #[test]
    fn valid_simple_export_has_no_errors() {
        let src = "\
@export
fn forward(x: Tensor<[4], f32>) -> Tensor<[4], f32>:
    return x
";
        let errs = parse_and_validate(src);
        assert!(errs.is_empty(), "expected no errors, got: {:?}", errs);
    }

    /// C5 step 6: the wrapper holds a tensor to its declared dtype's C API
    /// tag, so a dtype without one is refused here, naming it.
    #[test]
    fn export_tensor_dtype_without_a_c_tag_errors() {
        for (dtype, ok) in [("f32", true), ("f64", true), ("bf16", true), ("int32", true), ("int64", false), ("bool", false), ("fp8_e4m3", false), ("f8", false)] {
            let src = format!("@export\nfn f(x: Tensor<[4], {dtype}>) -> Tensor<[4], f32>:\n    return relu(x)\n");
            let diags = parse_and_validate(&src);
            let refused = diags.iter().any(|d| d.message.contains("has no C API dtype tag") && d.message.contains(dtype));
            assert_eq!(refused, !ok, "{dtype}: {diags:?}");
        }
        let ret = "@export\nfn f(x: Tensor<[4], f32>) -> (Tensor<[4], f32>, Tensor<[4], uint8>):\n    return (x, x)\n";
        let diags = parse_and_validate(ret);
        assert!(diags.iter().any(|d| d.message.contains("the return value is a `uint8` tensor")), "{diags:?}");
    }

    #[test]
    fn export_on_model_errors() {
        let src = "\
@export
model Foo:
    w: Tensor<[4], f32>
";
        let errs = parse_and_validate(src);
        assert!(
            errs.iter()
                .any(|d| d.message.contains("only be applied to functions")),
            "expected 'only be applied to functions' error, got: {:?}",
            errs
        );
    }

    #[test]
    fn export_empty_name_errors() {
        let src = "\
@export(name=\"\")
fn foo(x: Tensor<[4], f32>) -> Tensor<[4], f32>:
    return x
";
        let errs = parse_and_validate(src);
        assert!(
            errs.iter().any(|d| d.message.contains("cannot be empty")),
            "expected 'cannot be empty' error, got: {:?}",
            errs
        );
    }

    #[test]
    fn export_invalid_c_identifier_errors() {
        let src = "\
@export(name=\"123bad\")
fn foo(x: Tensor<[4], f32>) -> Tensor<[4], f32>:
    return x
";
        let errs = parse_and_validate(src);
        assert!(
            errs.iter().any(|d| d.message.contains("valid C identifier")),
            "expected 'valid C identifier' error, got: {:?}",
            errs
        );
    }

    #[test]
    fn export_unknown_kwarg_errors() {
        let src = "\
@export(other=1)
fn foo(x: Tensor<[4], f32>) -> Tensor<[4], f32>:
    return x
";
        let errs = parse_and_validate(src);
        assert!(
            errs.iter().any(|d| d.message.contains("'other'")),
            "expected 'other' error, got: {:?}",
            errs
        );
    }

    #[test]
    fn export_positional_arg_errors() {
        let src = "\
@export(\"positional\")
fn foo(x: Tensor<[4], f32>) -> Tensor<[4], f32>:
    return x
";
        let errs = parse_and_validate(src);
        assert!(
            errs.iter().any(|d| d.message.contains("positional")),
            "expected 'positional' error, got: {:?}",
            errs
        );
    }

    #[test]
    fn duplicate_export_errors() {
        let src = "\
@export
@export
fn foo(x: Tensor<[4], f32>) -> Tensor<[4], f32>:
    return x
";
        let errs = parse_and_validate(src);
        assert!(
            errs.iter().any(|d| d.message.contains("multiple times")),
            "expected 'multiple times' error, got: {:?}",
            errs
        );
    }

    #[test]
    fn export_function_referencing_model_field_produces_warning() {
        // An @export function that accesses a field on a Named-typed parameter
        // (model weight reference) should produce a warning.
        let src = "\
@export
fn predict(net: Net, x: Tensor<[4], f32>) -> Tensor<[4], f32>:
    return net.W @ x
";
        let diags = parse_and_validate(src);
        let warnings: Vec<_> = diags
            .iter()
            .filter(|d| d.level == nsl_errors::Level::Warning)
            .collect();
        assert!(
            warnings.iter().any(|d| d.message.contains("weight") && d.message.contains("predict")),
            "expected weight-reference warning for 'predict', got: {:?}",
            diags
        );
    }

    #[test]
    fn export_pure_function_has_no_weight_warning() {
        // An @export function with only tensor/scalar params and no field access
        // should not produce any weight warning.
        let src = "\
@export
fn add(a: Tensor<[4], f32>, b: Tensor<[4], f32>) -> Tensor<[4], f32>:
    return a + b
";
        let diags = parse_and_validate(src);
        let weight_warnings: Vec<_> = diags
            .iter()
            .filter(|d| {
                d.level == nsl_errors::Level::Warning && d.message.contains("weight")
            })
            .collect();
        assert!(
            weight_warnings.is_empty(),
            "unexpected weight warning: {:?}",
            diags
        );
    }

    #[test]
    fn export_model_method_without_self_produces_error() {
        let src = r#"
model Net:
    W: Tensor<[4, 4], f32>

    @export
    fn helper(x: Tensor<[4], f32>) -> Tensor<[4], f32>:
        return x
"#;
        let diags = parse_and_validate(src);
        let errors: Vec<_> = diags
            .iter()
            .filter(|d| d.level == nsl_errors::Level::Error)
            .collect();
        assert!(
            errors
                .iter()
                .any(|d| d.message.contains("requires `self`") && d.message.contains("helper")),
            "expected self-required error, got: {:?}",
            diags
        );
    }

    #[test]
    fn export_model_method_with_self_accesses_weights_no_warning() {
        let src = r#"
model Net:
    W: Tensor<[4, 4], f32>

    @export
    fn predict(self, x: Tensor<[4], f32>) -> Tensor<[4], f32>:
        return self.W @ x
"#;
        let diags = parse_and_validate(src);
        let weight_warnings: Vec<_> = diags
            .iter()
            .filter(|d| d.level == nsl_errors::Level::Warning && d.message.contains("weight"))
            .collect();
        assert!(
            weight_warnings.is_empty(),
            "@export model method with self should not warn; got: {:?}",
            diags
        );
    }

    #[test]
    fn export_top_level_with_model_field_still_warns() {
        let src = r#"
model Net:
    W: Tensor<[4, 4], f32>

@export
fn predict_toplevel(net: Net, x: Tensor<[4], f32>) -> Tensor<[4], f32>:
    return net.W @ x
"#;
        let diags = parse_and_validate(src);
        let warnings: Vec<_> = diags
            .iter()
            .filter(|d| d.level == nsl_errors::Level::Warning)
            .collect();
        assert!(
            warnings.iter().any(|d| d.message.contains("weight")),
            "top-level @export with model field should still warn; got: {:?}",
            diags
        );
    }

    #[test]
    fn export_method_accesses_non_tensor_field_errors() {
        let src = r#"
model Net:
    name: string
    W: Tensor<[4, 4], f32>

    @export
    fn predict(self, x: Tensor<[4], f32>) -> Tensor<[4], f32>:
        return self.name
"#;
        let diags = parse_and_validate(src);
        let errors: Vec<_> = diags
            .iter()
            .filter(|d| d.level == nsl_errors::Level::Error)
            .collect();
        assert!(
            errors
                .iter()
                .any(|d| d.message.contains("not a weight tensor") && d.message.contains("name")),
            "expected non-tensor field error, got: {:?}",
            diags
        );
    }

    #[test]
    fn export_method_accesses_valid_tensor_field_no_error() {
        let src = r#"
model Net:
    W: Tensor<[4, 4], f32>
    b: Tensor<[4], f32>

    @export
    fn predict(self, x: Tensor<[4], f32>) -> Tensor<[4], f32>:
        return (self.W @ x) + self.b
"#;
        let (diags, weight_map) = parse_and_validate_full(src);
        let errors: Vec<_> = diags
            .iter()
            .filter(|d| d.level == nsl_errors::Level::Error)
            .collect();
        assert!(errors.is_empty(), "expected no errors, got: {:?}", diags);
        // The weight_map should have two entries (self.W at index 0, self.b at index 1).
        assert_eq!(
            weight_map.len(),
            2,
            "expected 2 weight-index entries (W=0, b=1), got map: {:?}",
            weight_map
        );
        // Both indices must be 0 and 1 (order may vary by NodeId).
        let mut indices: Vec<usize> = weight_map.values().copied().collect();
        indices.sort_unstable();
        assert_eq!(indices, vec![0, 1], "expected indices [0, 1], got: {:?}", indices);
    }
}
