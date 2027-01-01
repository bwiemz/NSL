//! Whether a `[]` or `{}` can be advised to name its element type.
//!
//! Generated code takes an element of unknown type for an int. An annotated
//! container's elements are taken for the annotated type, whatever was put
//! there. So the advice is given only where
//!
//! - every value put in is of the element type by how it is written: a
//!   literal, arithmetic on such values, `float()`, `int()`, `str()`, `len()`,
//!   `.item()`, a read of the same container, or a name only ever given such
//!   values;
//! - what is read before the type is known is only shown (printed, formatted,
//!   compared), perhaps through a name that is only shown, or put back into the
//!   same container. A number may also be converted. Nothing read early may be
//!   tested for truth unless compared: `""`, `[]` and `-0.0` are true until
//!   the type is known. A `match` compares it only with literals of its own
//!   kind, and an `assert` message is a str;
//! - after that only numbers and strs are read out of it, never a list or dict
//!   inside it (which could be written through another name);
//! - only a str is read by member name, as in `d.key`: before the type is
//!   known, other values read that way are not all taken for what they are; and
//! - the container itself goes nowhere else.
//!
//! These are the allowed uses. A use the checker saw that is not allowed here,
//! whatever it is, gives no advice.

use std::collections::{HashMap, HashSet};

use nsl_ast::expr::{Arg, Expr, ExprKind, FStringPart, MatchArm, SubscriptKind};
use nsl_ast::operator::{AssignOp, BinOp, UnaryOp};
use nsl_ast::pattern::{Pattern, PatternKind};
use nsl_ast::stmt::{Stmt, StmtKind};
use nsl_ast::visitor::{walk_expr, walk_pattern, walk_stmt, Visitor};
use nsl_ast::{Module, NodeId, Symbol};
use nsl_errors::{Diagnostic, Span};
use nsl_lexer::Interner;

use crate::checker::TypeMap;
use crate::types::{display_type, Type};

/// What each name in an expression referred to: the span of its declaration,
/// which a builtin has none of.
pub(crate) type Names = HashMap<NodeId, (Symbol, Option<Span>)>;

/// A `let` of `[]` or `{}` without a type, and the type a store gave it.
pub(crate) struct Learned {
    pub name: Symbol,
    /// The span of the name the `let` binds.
    pub def: Span,
    pub ty: Type,
}

/// A warning to annotate one, given if the module still checks when it is.
pub(crate) struct Advice {
    pub def: Span,
    pub ty: Type,
    pub warning: Diagnostic,
}

/// The advice for those of `learned` that are read too early and only used in
/// the ways above. `types` are the types the module was checked with.
pub(crate) fn advise(
    module: &Module,
    names: &Names,
    types: &TypeMap,
    interner: &Interner,
    learned: Vec<Learned>,
) -> Vec<Advice> {
    if learned.is_empty() {
        return Vec::new();
    }
    let mut program = Program::default();
    program.visit_module(module);
    // A name the walk did not reach, or one the checker did not resolve.
    let unreached = names.iter().filter(|(id, _)| !program.idents.contains_key(id));
    let unresolved = program.idents.iter().filter(|(id, _)| !names.contains_key(id));
    let missed: Vec<Symbol> = unreached
        .map(|(_, &(name, _))| name)
        .chain(unresolved.map(|(_, &name)| name))
        .collect();
    program.unsure.extend(missed);

    let mut uses = Uses {
        program: &program,
        names,
        types,
        interner,
        containers: learned.iter().map(|l| (l.def, l.ty.clone())).collect(),
        allowed: HashSet::new(),
        misread: HashMap::new(),
        derived: Vec::new(),
    };
    uses.visit_module(module);

    // The declarations with a use that was not allowed.
    let refused: HashSet<Span> = names
        .iter()
        .filter(|(id, _)| !uses.allowed.contains(id))
        .filter_map(|(_, &(_, def))| def)
        .collect();
    learned
        .into_iter()
        .filter_map(|Learned { name, def, ty }| {
            let elem = element(&ty)?;
            let misread = matches!(
                elem,
                Type::Float | Type::F32 | Type::F64 | Type::Str | Type::List(_) | Type::Dict(..)
            );
            let annotation = annotation(&ty).filter(|_| misread)?;
            let sound = !program.unsure.contains(&name)
                && program.declared_once(def)
                && !refused.contains(&def)
                && uses.derived.iter().all(|d| {
                    d.container != def || (program.declared_once(d.def) && !refused.contains(&d.def))
                });
            let &read = uses.misread.get(&def).filter(|_| sound)?;
            let name = interner.resolve(name.0).unwrap_or("<unknown>");
            let warning = Diagnostic::warning(format!(
                "`{name}` is read before its element type is known: annotate it, `{name}: {annotation}`"
            ))
            .with_label(read, "an element read here is taken for an int")
            .with_label(def, "add the type here");
            Some(Advice { def, ty, warning })
        })
        .collect()
}

/// What a list or a dict holds.
fn element(ty: &Type) -> Option<&Type> {
    match ty {
        Type::List(elem) | Type::Dict(_, elem) => Some(elem),
        _ => None,
    }
}

/// A value that is copied out of a container: writing through the copy is not
/// possible.
fn is_scalar(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Int | Type::Int32 | Type::Int64 | Type::Float | Type::F32 | Type::F64 | Type::Bool | Type::Str
    )
}

/// `ty` as a `let` can annotate it, if it is made of numbers, bools, strs,
/// lists and dicts alone. Tensors are left out: annotating a dict of them
/// changes whether a write through a read reaches the dict.
fn annotation(ty: &Type) -> Option<String> {
    Some(match ty {
        Type::List(elem) => format!("List<{}>", annotation(elem)?),
        Type::Dict(key, elem) if **key == Type::Str => format!("Dict<str, {}>", annotation(elem)?),
        ty if is_scalar(ty) => display_type(ty),
        _ => return None,
    })
}

/// A value generated code converts and tests for truth the same way once it
/// knows the type.
fn is_number(ty: &Type) -> bool {
    *ty != Type::Str && is_scalar(ty)
}

fn has_unknown(ty: &Type) -> bool {
    match ty {
        Type::Unknown => true,
        Type::List(elem) => has_unknown(elem),
        Type::Dict(key, elem) => has_unknown(key) || has_unknown(elem),
        Type::Tuple(elems) => elems.iter().any(has_unknown),
        _ => false,
    }
}

/// `[]` or `{}`.
pub(crate) fn is_empty_container(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::ListLiteral(items) => items.is_empty(),
        ExprKind::DictLiteral(entries) => entries.is_empty(),
        ExprKind::Paren(inner) => is_empty_container(inner),
        _ => false,
    }
}

/// Adds the literals `pattern` compares with to `into`. False if it does
/// anything but compare.
fn literals<'p>(pattern: &'p Pattern, into: &mut Vec<&'p Expr>) -> bool {
    match &pattern.kind {
        PatternKind::Wildcard => true,
        PatternKind::Literal(literal) => {
            into.push(literal);
            true
        }
        PatternKind::Or(alternatives) => alternatives.iter().all(|p| literals(p, into)),
        _ => false,
    }
}

/// What a declaration gives its name.
enum Given {
    /// `let name = value`
    Value(Box<Expr>),
    /// `for name in iterable`
    Each(Box<Expr>),
    Other,
}

struct Binding {
    at: Span,
    /// The function or model it is in, 0 for none.
    body: usize,
    given: Given,
}

/// Every declaration and assignment of each name in the module.
#[derive(Default)]
struct Program {
    bindings: HashMap<Symbol, Vec<Binding>>,
    /// `name = value` and `name op= value`.
    writes: HashMap<Symbol, Vec<(AssignOp, Expr)>>,
    idents: HashMap<NodeId, Symbol>,
    /// Names with a use or an assignment that may have been missed.
    unsure: HashSet<Symbol>,
    /// Inside the target of an assignment to several names.
    overwriting: bool,
    body: usize,
    bodies: usize,
}

impl Program {
    fn bind(&mut self, name: Symbol, at: Span, given: Given) {
        self.bindings.entry(name).or_default().push(Binding { at, body: self.body, given });
    }

    /// Whether `def` declares `name` by a `let` or a pattern, not as a
    /// parameter or an import.
    fn binds(&self, name: Symbol, def: Span) -> bool {
        self.bindings.get(&name).is_some_and(|all| all.iter().any(|b| b.at == def))
    }

    /// Whether the name declared at `def` is declared nowhere else in that
    /// function: a `let` in a nested block writes the outer variable.
    fn declared_once(&self, def: Span) -> bool {
        self.bindings.values().any(|all| {
            all.iter()
                .find(|binding| binding.at == def)
                .is_some_and(|found| all.iter().filter(|b| b.body == found.body).count() == 1)
        })
    }
}

impl Visitor for Program {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::VarDecl { pattern, value, .. } => {
                if let PatternKind::Ident(name) = pattern.kind {
                    let given = match value {
                        Some(value) => Given::Value(Box::new(value.clone())),
                        None => Given::Other,
                    };
                    self.bind(name, pattern.span, given);
                    if let Some(value) = value {
                        self.visit_expr(value);
                    }
                    return;
                }
            }
            StmtKind::For { pattern, iterable, body } => {
                if let PatternKind::Ident(name) = pattern.kind {
                    self.bind(name, pattern.span, Given::Each(Box::new(iterable.clone())));
                    self.visit_expr(iterable);
                    self.visit_block(body);
                    return;
                }
            }
            StmtKind::Assign { target, op, value } => match target.kind {
                ExprKind::Ident(name) => {
                    self.writes.entry(name).or_default().push((*op, value.clone()));
                }
                ExprKind::Subscript { .. } | ExprKind::MemberAccess { .. } => {}
                // `(a, b) = ...`: what each is given is not followed.
                _ => {
                    self.overwriting = true;
                    self.visit_expr(target);
                    self.overwriting = false;
                }
            },
            StmtKind::FnDef(_) | StmtKind::ModelDef(_) => {
                let outer = self.body;
                self.bodies += 1;
                self.body = self.bodies;
                walk_stmt(self, stmt);
                self.body = outer;
                return;
            }
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_pattern(&mut self, pattern: &Pattern) {
        if let PatternKind::Ident(name) | PatternKind::Rest(Some(name)) = pattern.kind {
            self.bind(name, pattern.span, Given::Other);
        }
        walk_pattern(self, pattern);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if let ExprKind::Ident(name) = expr.kind {
            self.idents.insert(expr.id, name);
            if self.overwriting {
                self.unsure.insert(name);
            }
        }
        walk_expr(self, expr);
    }
}

/// A list or dict that is one of the containers, or inside one: `xs`, `xs[0]`,
/// `d.key`.
struct Path {
    /// The container's name, and where it is written.
    root: NodeId,
    at: Span,
    def: Span,
    ty: Type,
    /// How many elements down.
    depth: usize,
    /// Whether a step of it is by member name.
    by_name: bool,
}

/// A name bound to what was read early. It is held to the same uses.
struct Derived {
    def: Span,
    container: Span,
}

/// The walk that allows uses.
struct Uses<'a> {
    program: &'a Program,
    names: &'a Names,
    types: &'a TypeMap,
    interner: &'a Interner,
    containers: HashMap<Span, Type>,
    /// The names in expressions whose use is allowed.
    allowed: HashSet<NodeId>,
    /// The first read of each container that generated code gets wrong.
    misread: HashMap<Span, Span>,
    derived: Vec<Derived>,
}

impl Uses<'_> {
    /// `expr` as a read of a container that is one of the allowed ones.
    fn path(&self, expr: &Expr) -> Option<Path> {
        // Of the reads by member name, only a str's is allowed.
        self.reached(expr).filter(|path| !path.by_name || path.ty == Type::Str)
    }

    /// `expr` as any read of a container.
    fn reached(&self, expr: &Expr) -> Option<Path> {
        match &expr.kind {
            ExprKind::Paren(inner) => self.reached(inner),
            ExprKind::Ident(_) => {
                let def = self.names.get(&expr.id)?.1?;
                let ty = self.containers.get(&def)?.clone();
                Some(Path { root: expr.id, at: expr.span, def, ty, depth: 0, by_name: false })
            }
            ExprKind::Subscript { object, index } if matches!(**index, SubscriptKind::Index(_)) => {
                self.inside(object, false)
            }
            ExprKind::MemberAccess { object, .. } => self.inside(object, true),
            _ => None,
        }
    }

    fn inside(&self, object: &Expr, by_name: bool) -> Option<Path> {
        let mut path = self.reached(object)?;
        path.ty = match path.ty {
            Type::Dict(_, value) => *value,
            Type::List(elem) if !by_name => *elem,
            _ => return None,
        };
        path.by_name |= by_name;
        path.depth += 1;
        Some(path)
    }

    /// Whether the element type was still unknown at this use.
    fn early(&self, root: NodeId) -> bool {
        !self.types.get(&root).and_then(element).is_some_and(|elem| !elem.is_indeterminate())
    }

    /// Allow the use of `path`. `reads` is false where what the container
    /// holds is not looked at.
    fn allow(&mut self, path: &Path, reads: bool) {
        self.allowed.insert(path.root);
        if reads && self.early(path.root) {
            let first = self.misread.entry(path.def).or_insert(path.at);
            if path.at.start < first.start {
                *first = path.at;
            }
        }
    }

    fn accept(&mut self, used: &[&Expr], reads: bool) {
        for expr in used {
            match self.path(expr) {
                Some(path) => self.allow(&path, reads),
                None => {
                    self.allowed.insert(expr.id);
                }
            }
        }
    }

    /// The builtin `callee` names.
    fn builtin(&self, callee: &Expr) -> Option<&str> {
        match self.names.get(&callee.id) {
            Some(&(name, None)) => self.interner.resolve(name.0),
            _ => None,
        }
    }

    /// Whether `expr` gives a `want` at run time by how it is written. A read
    /// of the container `owner` does. A name does if everything ever given to
    /// it does; `within` is the one whose values are being looked at, which may
    /// use itself and no other. The reads and names this relies on go to `used`.
    fn is<'e>(
        &self,
        expr: &'e Expr,
        want: &Type,
        owner: Span,
        within: Option<Symbol>,
        used: &mut Vec<&'e Expr>,
    ) -> bool {
        if let Some(path) = self.path(expr) {
            used.push(expr);
            return path.def == owner && path.ty == *want;
        }
        let mut is = |expr: &'e Expr, want: &Type| self.is(expr, want, owner, within, used);
        match &expr.kind {
            ExprKind::Paren(inner) => is(inner, want),
            ExprKind::FloatLiteral(_) => *want == Type::Float,
            ExprKind::IntLiteral(_) => *want == Type::Int,
            ExprKind::BoolLiteral(_) => *want == Type::Bool,
            ExprKind::StringLiteral(_) | ExprKind::FString(_) => *want == Type::Str,
            ExprKind::UnaryOp { op: UnaryOp::Neg, operand } => {
                matches!(want, Type::Int | Type::Float) && is(operand, want)
            }
            ExprKind::BinaryOp { left, op, right } => {
                let arithmetic = matches!(
                    op,
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::FloorDiv | BinOp::Mod | BinOp::Pow
                );
                match want {
                    // One of the two a float, the other a float or an int.
                    Type::Float if arithmetic => {
                        if is(left, want) {
                            is(right, want) || is(right, &Type::Int)
                        } else {
                            is(left, &Type::Int) && is(right, want)
                        }
                    }
                    Type::Int if arithmetic && !matches!(op, BinOp::Div | BinOp::Pow) => {
                        is(left, want) && is(right, want)
                    }
                    Type::Str if *op == BinOp::Add => is(left, want) && is(right, want),
                    _ => false,
                }
            }
            ExprKind::ListLiteral(items) => {
                matches!(want, Type::List(elem) if items.iter().all(|item| is(item, elem)))
            }
            ExprKind::DictLiteral(entries) => matches!(
                want,
                Type::Dict(_, elem) if entries.iter().all(|(k, v)| is(k, &Type::Str) && is(v, elem))
            ),
            ExprKind::Call { callee, args } => match (self.builtin(callee), &callee.kind) {
                (Some("float"), _) => *want == Type::Float,
                (Some("int" | "len"), _) => *want == Type::Int,
                (Some("str"), _) => *want == Type::Str,
                (None, ExprKind::MemberAccess { object, member }) => {
                    *want == Type::Float
                        && args.is_empty()
                        && self.interner.resolve(member.0) == Some("item")
                        && self.types.get(&object.id).is_some_and(Type::is_tensor)
                }
                _ => false,
            },
            ExprKind::Ident(_) => {
                let Some(&(name, Some(def))) = self.names.get(&expr.id) else { return false };
                let ok = match within {
                    Some(itself) => itself == name && self.program.binds(name, def),
                    None => self.name_is(name, def, want, owner),
                };
                used.push(expr);
                ok
            }
            _ => false,
        }
    }

    fn name_is(&self, name: Symbol, def: Span, want: &Type, owner: Span) -> bool {
        let Some(bindings) = self.program.bindings.get(&name) else { return false };
        is_scalar(want)
            && !self.program.unsure.contains(&name)
            && self.program.binds(name, def)
            && bindings.iter().all(|b| match &b.given {
                Given::Value(value) => self.is(value, want, owner, Some(name), &mut Vec::new()),
                Given::Each(iterable) => match &iterable.kind {
                    ExprKind::Range { .. } => *want == Type::Int,
                    ExprKind::Call { callee, .. } if self.builtin(callee) == Some("range") => {
                        *want == Type::Int
                    }
                    _ => self.path(iterable).is_some_and(|path| {
                        path.def == owner
                            && match &path.ty {
                                Type::Dict(..) => *want == Type::Str,
                                ty => element(ty) == Some(want),
                            }
                    }),
                },
                Given::Other => false,
            })
            && self.program.writes.get(&name).into_iter().flatten().all(|(op, value)| {
                self.stores(want, *op, value, owner, Some(name), &mut Vec::new())
            })
    }

    /// Whether `target op value` leaves a `want` in a target holding a `want`.
    fn stores<'e>(
        &self,
        want: &Type,
        op: AssignOp,
        value: &'e Expr,
        owner: Span,
        within: Option<Symbol>,
        used: &mut Vec<&'e Expr>,
    ) -> bool {
        let mut is = |want: &Type| self.is(value, want, owner, within, used);
        match (op, want) {
            (AssignOp::Assign, _) => is(want),
            (AssignOp::DivAssign, Type::Int) => false,
            (_, Type::Float) => is(&Type::Float) || is(&Type::Int),
            (_, Type::Int) | (AssignOp::AddAssign, Type::Str) => is(want),
            _ => false,
        }
    }

    /// The container `expr` reads from, through operators.
    fn owner(&self, expr: &Expr) -> Option<Span> {
        if let Some(path) = self.path(expr) {
            return Some(path.def);
        }
        match &expr.kind {
            ExprKind::Paren(inner) | ExprKind::UnaryOp { operand: inner, .. } => self.owner(inner),
            ExprKind::BinaryOp { left, right, .. } => self.owner(left).or_else(|| self.owner(right)),
            ExprKind::Ident(_) => {
                let def = self.names.get(&expr.id)?.1?;
                self.derived.iter().find(|d| d.def == def).map(|d| d.container)
            }
            _ => None,
        }
    }

    /// Bind the name at `def` to what was read early from `container`.
    fn derive(&mut self, def: Span, container: Span) {
        self.derived.push(Derived { def, container });
    }

    /// `expr`'s value is looked at and dropped.
    fn shown(&mut self, expr: &Expr) {
        if let Some(path) = self.path(expr) {
            self.allow(&path, true);
            return;
        }
        match &expr.kind {
            ExprKind::Paren(inner) | ExprKind::UnaryOp { op: UnaryOp::Neg, operand: inner } => {
                self.shown(inner)
            }
            ExprKind::UnaryOp { op: UnaryOp::Not, operand } => self.tested(operand),
            ExprKind::Ident(_) => {
                self.allowed.insert(expr.id);
            }
            ExprKind::BinaryOp { left, op, right } => self.computed(expr, left, *op, right),
            ExprKind::Subscript { object, index } if matches!(**index, SubscriptKind::Slice { .. }) => {
                self.copied(object, true)
            }
            ExprKind::Call { callee, args }
                if matches!(self.builtin(callee), Some("sum" | "min" | "max" | "sorted" | "reversed")) =>
            {
                args.iter().for_each(|arg| self.copied(&arg.value, true));
            }
            _ => {}
        }
    }

    /// An operator whose result is only shown. Both sides must be of a known
    /// type by how they are written: a typed side and an untyped one are
    /// compiled differently.
    fn computed(&mut self, expr: &Expr, left: &Expr, op: BinOp, right: &Expr) {
        let Some(owner) = self.owner(expr) else { return };
        let mut used = Vec::new();
        let ok = if op.is_comparison() {
            // Ints compare with floats; anything else only with its own type.
            let numbers = [Type::Float, Type::Int];
            let strs = [Type::Str];
            let side = self.path(left).or_else(|| self.path(right)).map(|path| path.ty);
            let families: Vec<&[Type]> = match &side {
                Some(Type::Float | Type::Int) => vec![&numbers],
                Some(ty) => vec![std::slice::from_ref(ty)],
                None => vec![&numbers, &strs],
            };
            families.into_iter().any(|family| {
                used.clear();
                [left, right]
                    .iter()
                    .all(|side| family.iter().any(|want| self.is(side, want, owner, None, &mut used)))
            })
        } else {
            [Type::Float, Type::Int, Type::Str].iter().any(|want| {
                used.clear();
                self.is(expr, want, owner, None, &mut used)
            })
        };
        if ok {
            // `xs == []` compares lengths.
            self.accept(&used, !is_empty_container(left) && !is_empty_container(right));
        }
    }

    /// The truth of `expr` is taken. What was read early is taken for an int
    /// then, so that an empty str or list and `-0.0` are true: only a
    /// comparison of it may be.
    fn tested(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Paren(inner) | ExprKind::UnaryOp { op: UnaryOp::Not, operand: inner } => {
                self.tested(inner)
            }
            ExprKind::BinaryOp { left, op: BinOp::And | BinOp::Or, right } => {
                self.tested(left);
                self.tested(right);
            }
            ExprKind::BinaryOp { left, op, right } if op.is_comparison() => {
                self.computed(expr, left, *op, right)
            }
            _ => {
                if let Some(path) = self.path(expr) {
                    // A container is true if it holds anything, whatever that is.
                    if path.depth == 0 {
                        self.allow(&path, false);
                    } else if !self.early(path.root) {
                        self.allow(&path, true);
                    }
                }
            }
        }
    }

    /// `int()` or `float()` of `expr`, which for a str read early gives its
    /// address.
    fn converted(&mut self, expr: &Expr) {
        if let ExprKind::Paren(inner) = &expr.kind {
            return self.converted(inner);
        }
        let number = match self.path(expr) {
            Some(path) => is_number(&path.ty),
            // By how it is written: a key bound to another name is still a str.
            None => [Type::Float, Type::Int, Type::Bool].iter().any(|want| self.written_as(expr, want)),
        };
        if number {
            self.shown(expr);
        }
    }

    /// Whether `expr`, which reads a container, gives a `want` by how it is
    /// written.
    fn written_as(&self, expr: &Expr, want: &Type) -> bool {
        self.owner(expr).is_some_and(|owner| self.is(expr, want, owner, None, &mut Vec::new()))
    }

    /// `match subject:`. A literal is compared as the subject's type says:
    /// once that is known, `case none` stops the program, and `case true`
    /// matches a float that it did not.
    fn matched(&mut self, subject: &Expr, arms: &[MatchArm]) {
        let mut compared = Vec::new();
        if !arms.iter().all(|arm| literals(&arm.pattern, &mut compared)) {
            return;
        }
        // Each literal and the subject are of one of these.
        let kinds: [&[Type]; 3] = [&[Type::Float, Type::Int], &[Type::Str], &[Type::Bool]];
        let fits = compared.is_empty()
            || kinds.iter().any(|kind| {
                kind.iter().any(|want| self.written_as(subject, want))
                    && compared.iter().all(|literal| {
                        // A literal reads no container, so any owner does.
                        let owner = Span::DUMMY;
                        kind.iter().any(|want| self.is(literal, want, owner, None, &mut Vec::new()))
                    })
            });
        if fits {
            self.shown(subject);
        }
    }

    /// Numbers and strs are read out of `expr`. Once their type is known that
    /// is typed the same with the annotation; before, only where what comes of
    /// it is `shown`.
    fn copied(&mut self, expr: &Expr, shown: bool) {
        if let Some(path) = self.path(expr)
            && element(&path.ty).is_some_and(is_scalar)
            && (shown || !self.early(path.root))
        {
            self.allow(&path, true);
        }
    }

    /// `let name = value`.
    fn bound(&mut self, pattern: &Pattern, annotated: bool, value: &Expr) {
        if !matches!(pattern.kind, PatternKind::Ident(_)) {
            return;
        }
        let path = self.path(value);
        if annotated && path.as_ref().is_some_and(|p| p.depth > 0 && is_scalar(&p.ty)) {
            // The name is what it is declared to be.
            self.shown(value);
        } else if self.types.get(&value.id).is_some_and(has_unknown)
            && path.is_none_or(|p| p.depth > 0)
            && let Some(owner) = self.owner(value)
        {
            // What the name is typed as changes with the annotation.
            self.shown(value);
            self.derive(pattern.span, owner);
        }
    }

    /// `for pattern in iterable`.
    fn looped(&mut self, pattern: &Pattern, iterable: &Expr) {
        let Some(path) = self.path(iterable) else { return };
        // A dict's keys are strs whatever it holds.
        if !matches!(path.ty, Type::Dict(..)) && !element(&path.ty).is_some_and(is_scalar) {
            return;
        }
        if !self.early(path.root) {
            self.allowed.insert(path.root);
        } else if matches!(pattern.kind, PatternKind::Ident(_)) {
            self.allow(&path, true);
            self.derive(pattern.span, path.def);
        }
    }

    /// `target op value`.
    fn assigned(&mut self, target: &Expr, op: AssignOp, value: &Expr) {
        match &target.kind {
            ExprKind::Subscript { object, index } => {
                if matches!(**index, SubscriptKind::Index(_))
                    && let Some(path) = self.path(object)
                    && let Some(elem) = element(&path.ty)
                {
                    let mut used = Vec::new();
                    if self.stores(elem, op, value, path.def, None, &mut used) {
                        self.allow(&path, path.depth > 0 || op != AssignOp::Assign);
                        self.accept(&used, true);
                    }
                }
            }
            // A new, empty container under the same name.
            ExprKind::Ident(_) if op == AssignOp::Assign && is_empty_container(value) => {
                if let Some(path) = self.path(target) {
                    self.allow(&path, false);
                }
            }
            _ => {}
        }
    }

    fn called(&mut self, callee: &Expr, args: &[Arg]) {
        match self.builtin(callee) {
            Some("print" | "str") => args.iter().for_each(|arg| self.shown(&arg.value)),
            Some("float" | "int") => args.iter().for_each(|arg| self.converted(&arg.value)),
            Some("assert") => {
                if let [condition, message @ ..] = args {
                    self.tested(&condition.value);
                    // A message that is not a str does not build once its type
                    // is known.
                    for arg in message {
                        if self.written_as(&arg.value, &Type::Str) {
                            self.shown(&arg.value);
                        }
                    }
                }
            }
            Some("len") => args.iter().for_each(|arg| match self.path(&arg.value) {
                Some(path) => self.allow(&path, path.depth > 0),
                None => self.shown(&arg.value),
            }),
            Some("sum" | "min" | "max" | "sorted" | "reversed" | "enumerate" | "zip") => {
                args.iter().for_each(|arg| self.copied(&arg.value, false));
            }
            Some(_) => {}
            None => {
                if let ExprKind::MemberAccess { object, member } = &callee.kind
                    && matches!(self.interner.resolve(member.0), Some("append" | "push"))
                    && let [arg] = args
                    && let Some(path) = self.path(object)
                    && let Type::List(elem) = &path.ty
                {
                    let mut used = Vec::new();
                    if self.is(&arg.value, elem, path.def, None, &mut used) {
                        self.allow(&path, path.depth > 0);
                        self.accept(&used, true);
                    }
                }
            }
        }
    }

    /// `needle in haystack`.
    fn searched(&mut self, needle: &Expr, haystack: &Expr) {
        self.copied(haystack, false);
        let Some(path) = self.path(haystack) else { return };
        match &path.ty {
            // A key of any type is looked for as a str, annotated or not.
            Type::Dict(..) => self.allow(&path, path.depth > 0),
            // A list compares the needle as its elements' type says.
            Type::List(elem) => {
                let mut used = Vec::new();
                if self.is(needle, elem, path.def, None, &mut used) {
                    self.allow(&path, true);
                    self.accept(&used, true);
                }
            }
            _ => {}
        }
    }
}

impl Visitor for Uses<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::If { condition, elif_clauses, .. } => {
                self.tested(condition);
                elif_clauses.iter().for_each(|(condition, _)| self.tested(condition));
            }
            StmtKind::While { condition, .. } => self.tested(condition),
            StmtKind::Match { subject, arms } => self.matched(subject, arms),
            StmtKind::VarDecl { pattern, type_ann, value: Some(value), .. } => {
                self.bound(pattern, type_ann.is_some(), value);
            }
            StmtKind::For { pattern, iterable, .. } => self.looped(pattern, iterable),
            StmtKind::Assign { target, op, value } => {
                self.assigned(target, *op, value);
                // The target is written, not read: only its parts are walked.
                // Any other kind of target is not, so what it names stays
                // refused.
                match &target.kind {
                    ExprKind::Subscript { object, index } => {
                        self.visit_expr(object);
                        if let SubscriptKind::Index(key) = &**index {
                            if matches!(self.types.get(&object.id), Some(Type::Dict(..))) {
                                self.shown(key);
                            }
                            self.visit_expr(key);
                        }
                    }
                    ExprKind::MemberAccess { object, .. } => self.visit_expr(object),
                    _ => {}
                }
                self.visit_expr(value);
                return;
            }
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Call { callee, args } => self.called(callee, args),
            ExprKind::FString(parts) => {
                for part in parts {
                    if let FStringPart::Expr(field) = part {
                        self.shown(field);
                    }
                }
            }
            ExprKind::IfExpr { condition, .. } => self.tested(condition),
            ExprKind::BinaryOp { left, op: BinOp::In, right } => self.searched(left, right),
            ExprKind::BinaryOp { left, op, right } if op.is_comparison() => {
                self.copied(left, false);
                self.copied(right, false);
            }
            ExprKind::Subscript { object, index } => match &**index {
                SubscriptKind::Index(key) => {
                    if matches!(self.types.get(&object.id), Some(Type::Dict(..))) {
                        self.shown(key);
                    }
                }
                SubscriptKind::Slice { .. } => self.copied(object, false),
                SubscriptKind::MultiDim(_) => {}
            },
            ExprKind::ListComp { generators, .. } => {
                generators.iter().for_each(|g| self.copied(&g.iterable, false));
            }
            _ => {}
        }
        // A number or str read once its type is known is typed the same with
        // the annotation.
        if let Some(path) = self.path(expr)
            && path.depth > 0
            && is_scalar(&path.ty)
            && !self.early(path.root)
        {
            self.allow(&path, false);
        }
        walk_expr(self, expr);
    }
}
