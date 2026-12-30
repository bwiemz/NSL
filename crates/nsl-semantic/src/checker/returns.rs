//! A function that declares a return type returns on every path through its
//! body. NSL has no implicit return value (spec §1): a trailing expression is
//! discarded, so a body that reached its end had nothing to hand back. The
//! compiled function trapped there (SIGILL) where the value is a pointer and
//! returned zero where it is a float or a bool.

use super::*;

/// What running a statement, or a list of them, can end in.
#[derive(Clone, Copy, Default)]
struct Flow {
    /// Control can carry on past it.
    falls: bool,
    /// A `break` in it can leave the innermost loop around it.
    breaks: bool,
}

/// What an unguarded `case` accepts, as far as covering every value goes.
enum Covers {
    All,
    /// Variants of the subject's enum, or `true` and `false`.
    Values(Vec<String>),
}

impl TypeChecker<'_> {
    /// Refuse a body that can reach its end under a return type that needs a
    /// value. `what` is "function" or "method"; `ret` is the resolved type.
    /// Called with the body's own scope current, after the body is checked.
    pub(crate) fn check_missing_return(&mut self, what: &str, name: &str, def: &FnDef, ret: &Type) {
        let Some(annotation) = &def.return_type else { return };
        // `Type::Error` has been reported already, and so has an empty body:
        // only a syntax error leaves one (`pass` is a statement).
        if matches!(ret, Type::Void | Type::Error)
            || def.body.stmts.is_empty()
            || !self.stmts_flow(&def.body.stmts).falls
        {
            return;
        }
        let ty = match ret {
            // `-> _`
            Type::Unknown => "a value".to_string(),
            _ => self.describe(ret),
        };
        let mut error = Diagnostic::error(format!(
            "{what} `{name}` is missing a `return`: it declares a return value ({ty}), but its \
             body can reach the end without one"
        ))
        .with_label(annotation.span, "every path through the body must `return` one");
        // `x * 2` on the last line: the habit of a block expression.
        if let Some(StmtKind::Expr(last)) = def.body.stmts.last().map(|s| &s.kind)
            && !matches!(last.kind, ExprKind::NoneLiteral)
            && self.type_map.get(&last.id).is_some_and(|ty| *ty != Type::Void)
        {
            error = error.with_label(last.span, "this value is discarded: write `return` before it");
        }
        self.diagnostics.push(error.with_note(
            "a path may also end in `exit(..)`, `assert(false, ..)` or a `while true` loop with no \
             `break`",
        ));
    }

    /// Note a call of the builtin `exit`, or of `assert` on a constant false:
    /// neither comes back. `callee` is the id of the expression called.
    pub(crate) fn note_diverging_call(&mut self, callee: NodeId, builtin: &str, args: &[Arg]) {
        let diverges = match builtin {
            "exit" => true,
            "assert" => args.first().is_some_and(|a| constant_truth(&a.value) == Some(false)),
            _ => false,
        };
        if diverges {
            self.diverging_calls.insert(callee);
        }
    }

    fn stmts_flow(&self, stmts: &[Stmt]) -> Flow {
        let mut breaks = false;
        for stmt in stmts {
            let flow = self.stmt_flow(stmt);
            breaks |= flow.breaks;
            // What follows is never reached.
            if !flow.falls {
                return Flow { falls: false, breaks };
            }
        }
        Flow { falls: true, breaks }
    }

    fn stmt_flow(&self, stmt: &Stmt) -> Flow {
        let ends = Flow { falls: false, breaks: false };
        let carries_on = Flow { falls: true, breaks: false };
        match &stmt.kind {
            StmtKind::Return(_) | StmtKind::Continue => ends,
            StmtKind::Break => Flow { falls: false, breaks: true },
            StmtKind::Expr(expr) if self.is_diverging_call(expr) => ends,
            StmtKind::If { then_block, elif_clauses, else_block, .. } => {
                let blocks = std::iter::once(then_block)
                    .chain(elif_clauses.iter().map(|(_, block)| block))
                    .chain(else_block.iter());
                // Without an `else`, every condition may be false.
                let mut all = Flow { falls: else_block.is_none(), breaks: false };
                for block in blocks {
                    let flow = self.stmts_flow(&block.stmts);
                    all.falls |= flow.falls;
                    all.breaks |= flow.breaks;
                }
                all
            }
            // Its `break`s are its own: they are what leaves a `while true`.
            StmtKind::While { condition, body } => Flow {
                falls: constant_truth(condition) != Some(true)
                    || self.stmts_flow(&body.stmts).breaks,
                breaks: false,
            },
            StmtKind::Match { subject, arms } => self.match_flow(subject, arms),
            StmtKind::Decorated { stmt, .. } => self.stmt_flow(stmt),
            _ => carries_on,
        }
    }

    fn is_diverging_call(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Paren(inner) => self.is_diverging_call(inner),
            ExprKind::Call { callee, .. } => self.diverging_calls.contains(&callee.id),
            _ => false,
        }
    }

    /// A `match` carries on where an arm does, or where no arm accepts the
    /// subject: that is where neither a catch-all nor the unguarded cases
    /// together cover every value.
    fn match_flow(&self, subject: &Expr, arms: &[MatchArm]) -> Flow {
        let ty = self
            .type_map
            .get(&subject.id)
            .map_or(&Type::Unknown, Type::strip_borrow);
        let mut covered: HashSet<String> = HashSet::new();
        let mut all = Flow::default();
        let mut exhaustive = false;
        for arm in arms {
            let flow = self.stmts_flow(&arm.body.stmts);
            all.falls |= flow.falls;
            all.breaks |= flow.breaks;
            if arm.guard.is_some() {
                continue;
            }
            match self.covers(&arm.pattern, ty) {
                Covers::All => exhaustive = true,
                Covers::Values(values) => {
                    covered.extend(values);
                    exhaustive = self.covers_every_value(ty, &covered);
                }
            }
            // No later arm is reached.
            if exhaustive {
                break;
            }
        }
        all.falls |= !exhaustive;
        all
    }

    /// Whether the variants, or `true` and `false`, that the cases name are
    /// every value the subject can have.
    fn covers_every_value(&self, subject: &Type, covered: &HashSet<String>) -> bool {
        let names = |variants: &mut dyn Iterator<Item = Symbol>| -> Vec<String> {
            variants.map(|v| self.resolve_name(v)).collect()
        };
        let bools = vec!["true".to_string(), "false".to_string()];
        let all_covered = |values: &[String]| values.iter().all(|v| covered.contains(v));
        match subject {
            Type::Enum { variants, .. } => all_covered(&names(&mut variants.iter().map(|v| v.0))),
            Type::Bool => all_covered(&bools),
            // A forward call, say, whose signature was read before the enum
            // it returns (`Unknown`, or `Error` where the enum is below the
            // function too). The cases are held to the enums of this module
            // they can all belong to; where there is none (an imported enum),
            // the match is not judged.
            Type::Unknown | Type::Error => {
                let mut meant = self
                    .enum_variants
                    .iter()
                    .map(|variants| names(&mut variants.iter().copied()))
                    .chain([bools.clone()])
                    .filter(|values| covered.iter().all(|c| values.contains(c)))
                    .peekable();
                meant.peek().is_none() || meant.any(|values| all_covered(&values))
            }
            _ => false,
        }
    }

    /// Read a pattern as `compile_pattern_test` in code generation does.
    fn covers(&self, pattern: &Pattern, subject: &Type) -> Covers {
        match &pattern.kind {
            PatternKind::Wildcard => Covers::All,
            // A variant of the subject's enum, or else a name that binds it.
            PatternKind::Ident(name) => match subject {
                Type::Enum { variants, .. } if variants.iter().any(|(v, _)| v == name) => {
                    Covers::Values(vec![self.resolve_name(*name)])
                }
                // Of an unknown subject, any enum's variant is a test.
                Type::Unknown | Type::Error if self.names_variant(*name) => {
                    Covers::Values(vec![self.resolve_name(*name)])
                }
                _ => Covers::All,
            },
            PatternKind::Constructor { path, .. } => {
                Covers::Values(path.last().map(|v| self.resolve_name(*v)).into_iter().collect())
            }
            PatternKind::Literal(literal) => match literal.kind {
                ExprKind::BoolLiteral(value) => Covers::Values(vec![value.to_string()]),
                _ => Covers::Values(Vec::new()),
            },
            PatternKind::Or(alternatives) => {
                let mut values = Vec::new();
                for alternative in alternatives {
                    match self.covers(alternative, subject) {
                        Covers::All => return Covers::All,
                        Covers::Values(more) => values.extend(more),
                    }
                }
                Covers::Values(values)
            }
            _ => Covers::Values(Vec::new()),
        }
    }

    fn names_variant(&self, name: Symbol) -> bool {
        // An enum further down has not declared its variants as names yet.
        if self.enum_variants.iter().any(|variants| variants.contains(&name)) {
            return true;
        }
        self.scopes.lookup(self.current_scope, name).is_some_and(|(_, info)| match &info.ty {
            Type::Enum { variants, .. } => variants.iter().any(|(v, _)| *v == name),
            Type::Function { ret, .. } => {
                matches!(&**ret, Type::Enum { variants, .. } if variants.iter().any(|(v, _)| *v == name))
            }
            _ => false,
        })
    }
}

/// The truth of a condition written as a literal.
fn constant_truth(expr: &Expr) -> Option<bool> {
    match &expr.kind {
        ExprKind::BoolLiteral(value) => Some(*value),
        ExprKind::IntLiteral(value) => Some(*value != 0),
        ExprKind::Paren(inner) => constant_truth(inner),
        _ => None,
    }
}
