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

/// What the unguarded cases of a `match` test its subject for.
#[derive(Default)]
struct Cases {
    /// The tags they compare it with, as code generation resolves them;
    /// `true` is 1.
    tags: HashSet<usize>,
    /// What each qualified case says the subject is: how many values it has,
    /// and the names of its variants. `true` and `false` say `bool`.
    named: Vec<(usize, Vec<Symbol>)>,
    /// The variants written alone, of a subject of unknown type.
    bare: Vec<Symbol>,
    /// A case is qualified with an enum this module cannot see.
    unseen: bool,
}

impl TypeChecker<'_> {
    /// Refuse a body that can reach its end under a return type that needs a
    /// value. `what` is "function" or "method"; `ret` is the resolved type.
    /// Called with the body's own scope current, after the body is checked.
    pub(crate) fn check_missing_return(&mut self, what: &str, name: &str, def: &FnDef, ret: &Type) {
        let Some(annotation) = def.return_type else { return };
        // `Type::Error` has been reported already, and so has an empty body:
        // only a syntax error leaves one (`pass` is a statement).
        let body_stmts = self.arena.stmts(def.body.stmts);
        if matches!(ret, Type::Void | Type::Error)
            || body_stmts.is_empty()
            || !self.stmts_flow(body_stmts).falls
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
        .with_label(
            self.arena.type_span(annotation),
            "every path through the body must `return` one",
        );
        // `x * 2` on the last line: the habit of a block expression.
        if let Some(&last_stmt) = body_stmts.last()
            && let StmtKind::Expr(last) = *self.arena.stmt_kind(last_stmt)
            && !matches!(self.arena.expr_kind(last), ExprKind::NoneLiteral)
            && self
                .type_map
                .get(&self.arena.expr_id(last))
                .is_some_and(|ty| *ty != Type::Void)
        {
            error = error.with_label(
                self.arena.expr_span(last),
                "this value is discarded: write `return` before it",
            );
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
            "assert" => args
                .first()
                .is_some_and(|a| constant_truth(self.arena, a.value) == Some(false)),
            _ => false,
        };
        if diverges {
            self.diverging_calls.insert(callee);
        }
    }

    fn stmts_flow(&self, stmts: &[StmtId]) -> Flow {
        let mut breaks = false;
        for &stmt in stmts {
            let flow = self.stmt_flow(stmt);
            breaks |= flow.breaks;
            // What follows is never reached.
            if !flow.falls {
                return Flow { falls: false, breaks };
            }
        }
        Flow { falls: true, breaks }
    }

    fn stmt_flow(&self, stmt: StmtId) -> Flow {
        let ends = Flow { falls: false, breaks: false };
        let carries_on = Flow { falls: true, breaks: false };
        match *self.arena.stmt_kind(stmt) {
            StmtKind::Return(_) | StmtKind::Continue | StmtKind::Fail(_) => ends,
            StmtKind::Provide { body, .. } | StmtKind::WithGrad { body, .. } => {
                self.stmts_flow(self.arena.stmts(body.stmts))
            }
            StmtKind::Break => Flow { falls: false, breaks: true },
            StmtKind::Expr(expr) if self.is_diverging_call(expr) => ends,
            StmtKind::If { then_block, elif_clauses, else_block, .. } => {
                let blocks: Vec<Block> = std::iter::once(then_block)
                    .chain(self.arena.elifs(elif_clauses).iter().map(|(_, block)| *block))
                    .chain(else_block)
                    .collect();
                // Without an `else`, every condition may be false.
                let mut all = Flow { falls: else_block.is_none(), breaks: false };
                for block in blocks {
                    let flow = self.stmts_flow(self.arena.stmts(block.stmts));
                    all.falls |= flow.falls;
                    all.breaks |= flow.breaks;
                }
                all
            }
            // Its `break`s are its own: they are what leaves a `while true`.
            StmtKind::While { condition, body } => Flow {
                falls: constant_truth(self.arena, condition) != Some(true)
                    || self.stmts_flow(self.arena.stmts(body.stmts)).breaks,
                breaks: false,
            },
            StmtKind::Match { subject, arms } => self.match_flow(subject, self.arena.match_arms(arms)),
            StmtKind::Decorated { stmt, .. } => self.stmt_flow(stmt),
            _ => carries_on,
        }
    }

    fn is_diverging_call(&self, expr: ExprId) -> bool {
        match *self.arena.expr_kind(expr) {
            ExprKind::Paren(inner) => self.is_diverging_call(inner),
            ExprKind::Call { callee, .. } => {
                self.diverging_calls.contains(&self.arena.expr_id(callee))
            }
            _ => false,
        }
    }

    /// A `match` carries on where an arm does, or where no arm accepts the
    /// subject: that is where neither a catch-all nor the unguarded cases
    /// together cover every value.
    fn match_flow(&self, subject: ExprId, arms: &[MatchArm]) -> Flow {
        let subj_id = self.arena.expr_id(subject);
        let ty = self
            .type_map
            .get(&subj_id)
            .map_or(&Type::Unknown, Type::strip_borrow);
        let typed = matches!(ty, Type::Enum { .. } | Type::Bool);
        let mut cases = Cases::default();
        let mut all = Flow::default();
        let mut exhaustive = false;
        for arm in arms {
            let flow = self.stmts_flow(self.arena.stmts(arm.body.stmts));
            all.falls |= flow.falls;
            all.breaks |= flow.breaks;
            if arm.guard.is_some() {
                continue;
            }
            // No later arm is reached after a catch-all.
            if self.read_case(arm.pattern, ty, &mut cases) {
                exhaustive = true;
                break;
            }
            exhaustive = self.covers_every_value(ty, &cases);
            // Nor after every value of a typed subject. Of an unknown one that
            // is a guess: a later `case _` that falls through still counts.
            if exhaustive && typed {
                break;
            }
        }
        all.falls |= !exhaustive;
        all
    }

    /// Whether the tests the cases make leave out no value of the subject.
    fn covers_every_value(&self, subject: &Type, cases: &Cases) -> bool {
        let all_of = |values: usize| (0..values).all(|tag| cases.tags.contains(&tag));
        match subject {
            Type::Enum { variants, .. } => all_of(variants.len()),
            Type::Bool => all_of(2),
            // A forward call, say, whose signature was read before the enum
            // it returns (`Unknown`, or `Error` where the enum is below the
            // function too). A qualified case says what the subject is; bare
            // names alone leave it any enum that has them all. Each of those
            // has to be covered, and where there is none the match is not
            // exhaustive. An enum the module cannot see is not judged.
            Type::Unknown | Type::Error => {
                let fits = |variants: &[Symbol]| cases.bare.iter().all(|n| variants.contains(n));
                let meant: Vec<usize> = if cases.named.is_empty() {
                    let local = self.enum_variants.iter().map(|(_, variants)| variants.clone());
                    local.chain(self.imported_enums()).filter(|v| fits(v)).map(|v| v.len()).collect()
                } else if cases.named.iter().all(|(_, variants)| fits(variants)) {
                    cases.named.iter().map(|(values, _)| *values).collect()
                } else {
                    Vec::new()
                };
                cases.unseen || !meant.is_empty() && meant.into_iter().all(all_of)
            }
            _ => false,
        }
    }

    /// Read a pattern as `compile_pattern_test` in code generation does,
    /// noting what it tests for. True if it accepts everything.
    fn read_case(&self, pattern: PatternId, subject: &Type, cases: &mut Cases) -> bool {
        match *self.arena.pattern_kind(pattern) {
            PatternKind::Wildcard => return true,
            // A variant of the subject's enum, or else a name that binds it.
            PatternKind::Ident(name) => return !self.read_bare(name, subject, cases),
            PatternKind::Constructor { path, .. } => match self.arena.symbols(path) {
                // `Red()` binds nothing.
                [name] => {
                    self.read_bare(*name, subject, cases);
                }
                path_syms @ [.., owner, variant] => {
                    // The tag is the written enum's, whatever the subject is.
                    let variants = match subject {
                        Type::Enum { name, .. } if name == owner => variants_of(subject),
                        _ => self.named_enum(path_syms),
                    };
                    let Some(variants) = variants else {
                        cases.unseen = true;
                        return false;
                    };
                    if let Some(tag) = variants.iter().position(|v| v == variant) {
                        cases.tags.insert(tag);
                        cases.named.push((variants.len(), variants));
                    }
                }
                [] => {}
            },
            PatternKind::Literal(literal) => {
                if let ExprKind::BoolLiteral(value) = *self.arena.expr_kind(literal) {
                    cases.tags.insert(usize::from(value));
                    cases.named.push((2, Vec::new()));
                }
            }
            PatternKind::Or(alternatives) => {
                return self
                    .arena
                    .patterns(alternatives)
                    .iter()
                    .any(|&a| self.read_case(a, subject, cases));
            }
            _ => {}
        }
        false
    }

    /// Note the test a variant written alone makes, if it makes one.
    fn read_bare(&self, name: Symbol, subject: &Type, cases: &mut Cases) -> bool {
        let tag = match subject {
            Type::Enum { variants, .. } => variants.iter().position(|(v, _)| *v == name),
            // Of an unknown subject, a variant of any enum here is a test.
            // Code generation takes the last enum that has the name.
            Type::Unknown | Type::Error => {
                let tag = self
                    .enum_variants
                    .iter()
                    .rev()
                    .find_map(|(_, variants)| variants.iter().position(|v| *v == name));
                if tag.is_some() {
                    cases.bare.push(name);
                }
                tag
            }
            _ => None,
        };
        cases.tags.extend(tag);
        tag.is_some()
    }

    /// The variants of the enum in `Enum.Variant` or `module.Enum.Variant`:
    /// one of this module's (perhaps further down) or an imported one.
    fn named_enum(&self, path: &[Symbol]) -> Option<Vec<Symbol>> {
        let [.., owner, _] = path else { return None };
        if let Some((_, variants)) = self.enum_variants.iter().find(|(name, _)| name == owner) {
            return Some(variants.clone());
        }
        let ty_of = |name| self.scopes.lookup(self.current_scope, name).map(|(_, info)| &info.ty);
        match path {
            [module, owner, _] => match ty_of(*module)? {
                Type::Module { exports } => variants_of(exports.get(owner)?),
                _ => None,
            },
            _ => variants_of(ty_of(*owner)?),
        }
    }

    /// The variants of each enum imported by name, or along with its module.
    fn imported_enums(&self) -> impl Iterator<Item = Vec<Symbol>> + '_ {
        self.import_types.values().flat_map(|ty| match ty {
            Type::Module { exports } => exports.values().filter_map(|t| variants_of(t)).collect(),
            _ => variants_of(ty).into_iter().collect::<Vec<_>>(),
        })
    }
}

fn variants_of(ty: &Type) -> Option<Vec<Symbol>> {
    match ty {
        Type::Enum { variants, .. } => Some(variants.iter().map(|v| v.0).collect()),
        _ => None,
    }
}

/// The truth of a condition written as a literal.
fn constant_truth(arena: &AstArena, expr: ExprId) -> Option<bool> {
    match *arena.expr_kind(expr) {
        ExprKind::BoolLiteral(value) => Some(value),
        ExprKind::IntLiteral(value) => Some(value != 0),
        ExprKind::Paren(inner) => constant_truth(arena, inner),
        _ => None,
    }
}
