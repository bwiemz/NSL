//! Local values named like something the program reaches by name.
//!
//! Code generation looks functions, constructors, kernels and builtins up by
//! their bare name. So a call of a parameter or variable with such a name ran
//! the function or the builtin, without a word. The front end writes those
//! calls out as calls of the value ([`crate::Rewrite::CallValue`]), and a read
//! of such a value from where code generation cannot see it is refused.

use super::*;

/// Whether the value bound in a scope can be read from the current one.
pub(crate) enum Reach {
    Visible,
    /// The nested function whose body this is, which calls itself by name.
    Myself,
    /// A constructor parameter, read in a method, which does not have it: the
    /// name means there what it does outside the model.
    Absent,
    Unseen,
}

impl<'a> TypeChecker<'a> {
    /// Note the names that mean something besides a local value. Called once
    /// the declarations of the module are collected, before any statement is
    /// checked: the root scope then holds the builtins, the imports and the
    /// declared functions and types.
    pub(crate) fn collect_program_names(&mut self, stmts: &[StmtId]) {
        self.program_names = self.scopes.names(ScopeId::ROOT).collect();
        self.declared_names = self
            .program_names
            .iter()
            .copied()
            .filter(|sym| {
                self.scopes.lookup(ScopeId::ROOT, *sym).is_some_and(|(_, info)| !info.is_builtin)
            })
            .collect();
        let mut worklist: Vec<StmtId> = stmts.to_vec();
        while let Some(stmt) = worklist.pop() {
            match *self.arena.stmt_kind(stmt) {
                StmtKind::Decorated { stmt, .. } => worklist.push(stmt),
                StmtKind::EnumDef(def) => {
                    for v in self.arena.enum_variants(def.variants) {
                        self.program_names.insert(v.name);
                        self.declared_names.insert(v.name);
                    }
                }
                StmtKind::KernelDef(kernel) => {
                    self.program_names.insert(kernel.name);
                    self.declared_names.insert(kernel.name);
                }
                _ => {}
            }
        }
    }

    /// The scope binding `sym`, where `sym` here is a variable, a parameter or
    /// a nested function whose name also means a function, a model, a builtin
    /// or the like.
    fn shadowing_scope(&self, sym: Symbol) -> Option<ScopeId> {
        if !self.program_names.contains(&sym) {
            return None;
        }
        let (sid, info) = self.scopes.lookup(self.current_scope, sym)?;
        let value = !info.is_builtin
            && (self.value_bindings.contains(&(sid, sym))
                || (sid != ScopeId::ROOT && self.fn_bindings.contains(&(sid, sym))));
        value.then_some(sid)
    }

    fn reach(&self, sid: ScopeId, sym: Symbol) -> Reach {
        let mut scope = self.current_scope;
        let mut in_lambda = false;
        let mut in_function = false;
        while scope != sid {
            // A lambda's body is compiled on its own, so it does not have
            // the name of the function it is written in.
            if !in_lambda
                && self.fn_bodies.get(&scope) == Some(&sym)
                && self.scopes.parent(scope) == Some(sid)
            {
                return Reach::Myself;
            }
            match self.scopes.kind(scope) {
                ScopeKind::Lambda => in_lambda = true,
                ScopeKind::Method if self.scopes.kind(sid) == ScopeKind::Model => {
                    return Reach::Absent;
                }
                // A model's scope is that of its field initialisers, which
                // are compiled in its constructor, outside the module's body.
                ScopeKind::Function | ScopeKind::Method | ScopeKind::Model => in_function = true,
                _ => {}
            }
            let Some(parent) = self.scopes.parent(scope) else { break };
            scope = parent;
        }
        if in_function { Reach::Unseen } else { Reach::Visible }
    }

    /// Whether a call of the name `sym` here is to be a call of the value it
    /// holds, and not of what else the name means.
    ///
    /// Not of a nested function named like a builtin only: code generation
    /// calls that by its name, and judges what it keeps by its body. A `for`
    /// takes `range(..)` for the builtin without looking, so that one is.
    pub(crate) fn calls_shadowing_value(&self, sym: Symbol) -> bool {
        self.shadowing_scope(sym).is_some_and(|sid| {
            let by_name = !self.declared_names.contains(&sym)
                && self.fn_bindings.contains(&(sid, sym))
                && self.resolve_name(sym) != "range";
            !by_name && matches!(self.reach(sid, sym), Reach::Visible)
        })
    }

    /// Whether a call of `sym` here calls a variable or a parameter, and not a
    /// nested function, whose declaration names its parameters.
    pub(crate) fn calls_shadowing_variable(&self, sym: Symbol) -> bool {
        self.calls_shadowing_value(sym)
            && self.shadowing_scope(sym).is_some_and(|sid| self.value_bindings.contains(&(sid, sym)))
    }

    /// Refuse a read of a value that hides another meaning of its name from
    /// where the value is not there: a function or a field initialiser does
    /// not see the variables of its module or of the function around it, and
    /// would take the name for the function or builtin.
    pub(crate) fn refuse_unseen_value(&mut self, sym: Symbol, span: Span) {
        let Some(sid) = self.shadowing_scope(sym) else { return };
        if !matches!(self.reach(sid, sym), Reach::Unseen) {
            return;
        }
        // Code generation refuses a module variable that hides only a builtin,
        // and it reads a module's `const` scalar, which is folded.
        if sid == ScopeId::ROOT && !self.declared_names.contains(&sym) {
            return;
        }
        if sid == ScopeId::ROOT
            && self.scopes.lookup(sid, sym).is_some_and(|(_, info)| {
                let scalar = matches!(
                    info.ty,
                    Type::Int
                        | Type::Float
                        | Type::Bool
                        | Type::Str
                        | Type::F32
                        | Type::F64
                        | Type::Int32
                        | Type::Int64
                );
                info.is_const && scalar
            })
        {
            return;
        }
        let name = self.resolve_name(sym);
        let bound = if sid == ScopeId::ROOT {
            "the module's variable"
        } else if self.fn_bindings.contains(&(sid, sym)) {
            "a nested function of an enclosing function"
        } else {
            "a variable of an enclosing function"
        };
        self.diagnostics.push(
            Diagnostic::error(format!(
                "`{name}` here is {bound}, which this code cannot see"
            ))
            .with_label(span, "not visible here")
            .with_note(format!(
                "neither a function nor a field initialiser sees the variables around it, nor \
                 does a lambda see the nested function it is written in; `{name}` also names \
                 something else: rename one of the two, or pass the value as a parameter"
            )),
        );
    }
}
