//! Who holds what comes back, where the checker does not know.
//!
//! Under `-> Tensor` the caller takes the returned tensor for its own. A value
//! of unknown type may be one the function was only lent: what a parameter
//! holds, an element or a field of something, a global. It takes a reference
//! to such a value and to no other, because nothing gives back the reference
//! to a value it made.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{types as cl_types, InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;

use nsl_ast::decl::Param;
use nsl_ast::expr::{Expr, ExprKind};
use nsl_ast::operator::AssignOp;
use nsl_ast::stmt::{Stmt, StmtKind};
use nsl_ast::visitor::{walk_expr, walk_stmt, Visitor};
use nsl_ast::Symbol;
use nsl_semantic::types::Type;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::stored_refs::pattern_names;
use crate::tuple_ownership::unparen;

/// What a function declared `-> Tensor` can hand back without holding.
pub(crate) struct ReturnSources {
    /// The incoming values of the parameters that may hold a tensor.
    params: Vec<Value>,
    body: Bindings,
}

/// What the names of one function body are bound to.
#[derive(Default)]
struct Bindings {
    params: HashSet<Symbol>,
    /// `let name = value` and `name = value`.
    values: HashMap<Symbol, Vec<Expr>>,
    /// Names a pattern binds: `for`, `while let`, `match`, destructuring,
    /// comprehensions and `grad`.
    patterns: HashSet<Symbol>,
}

impl Visitor for Bindings {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            // Bodies of their own.
            StmtKind::FnDef(_) | StmtKind::ModelDef(_) => return,
            StmtKind::VarDecl { pattern, value, .. } => match (&pattern.kind, value) {
                (nsl_ast::pattern::PatternKind::Ident(name), Some(value)) => {
                    self.values.entry(*name).or_default().push(value.clone());
                }
                _ => pattern_names(pattern, &mut self.patterns),
            },
            StmtKind::Assign { target, op: AssignOp::Assign, value } => {
                if let ExprKind::Ident(name) = target.kind {
                    self.values.entry(name).or_default().push(value.clone());
                }
            }
            StmtKind::For { pattern, .. } | StmtKind::WhileLet { pattern, .. } => {
                pattern_names(pattern, &mut self.patterns);
            }
            StmtKind::Match { arms, .. } => {
                for arm in arms {
                    pattern_names(&arm.pattern, &mut self.patterns);
                }
            }
            StmtKind::GradBlock(grad) => {
                if let Some(outputs) = &grad.outputs {
                    pattern_names(outputs, &mut self.patterns);
                }
            }
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if let ExprKind::ListComp { generators, .. } = &expr.kind {
            for generator in generators {
                pattern_names(&generator.pattern, &mut self.patterns);
            }
        }
        walk_expr(self, expr);
    }
}

impl Compiler<'_> {
    /// Call where a function's body starts: its parameters still hold what
    /// the caller passed.
    pub(crate) fn note_return_sources(
        &self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        params: &[Param],
        body: &[Stmt],
    ) {
        if !state.returns_tensor {
            return;
        }
        let mut bindings = Bindings::default();
        let mut values = Vec::new();
        for param in params {
            bindings.params.insert(param.name);
            if param.type_ann.is_some() && !self.declares_tensor(param.type_ann.as_ref()) {
                continue;
            }
            if let Some(&(var, cl_types::I64)) = state.variables.get(&param.name) {
                values.push(builder.use_var(var));
            }
        }
        for stmt in body {
            bindings.visit_stmt(stmt);
        }
        state.return_sources = Some(Rc::new(ReturnSources { params: values, body: bindings }));
    }

    /// `return expr` under `-> Tensor`, where `value`'s type is unknown: take
    /// a reference for the caller if the function only borrows it.
    pub(crate) fn retain_lent_return(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: &Expr,
        value: Value,
    ) -> Result<(), CodegenError> {
        let Some(sources) = state.return_sources.clone() else {
            return Ok(());
        };
        if state.cleanup.tensor_temporaries.contains(&value) {
            return Ok(());
        }
        let lent = if self.stored_refs.returns_param(expr.id)
            || self.return_may_borrow(state, &sources, expr, &mut HashSet::new())
        {
            value
        } else if sources.params.is_empty() {
            return Ok(());
        } else {
            // A parameter's tensor, under whatever name or expression.
            let mut lent = builder.ins().iconst(cl_types::I64, 0);
            for &param in &sources.params {
                let same = builder.ins().icmp(IntCC::Equal, value, param);
                lent = builder.ins().select(same, value, lent);
            }
            lent
        };
        self.compile_call_by_name(builder, "nsl_tensor_retain", &[lent])?;
        Ok(())
    }

    /// Whether `expr` may hand out a tensor somebody else holds, other than a
    /// parameter's (those are told apart by their value).
    fn return_may_borrow(
        &self,
        state: &FuncState,
        sources: &ReturnSources,
        expr: &Expr,
        seen: &mut HashSet<Symbol>,
    ) -> bool {
        let expr = unparen(expr);
        match &expr.kind {
            ExprKind::Ident(name) => {
                if state.borrowed_batch_symbols.contains(name) || sources.body.patterns.contains(name)
                {
                    return true;
                }
                let Some(values) = sources.body.values.get(name) else {
                    // A global or a captured name, unless it is a parameter.
                    return !sources.body.params.contains(name);
                };
                seen.insert(*name)
                    && values
                        .iter()
                        .any(|value| self.return_may_borrow(state, sources, value, seen))
            }
            ExprKind::Subscript { object, .. } => {
                !self.is_tensor_copy_subscript(expr)
                    && !self.reads_tuple_tensor(expr)
                    && !matches!(self.node_type(object.id), Type::Dict(_, _))
            }
            ExprKind::MemberAccess { object, .. } => {
                !self.is_tensor_transpose_property(expr)
                    && !matches!(self.node_type(object.id), Type::Dict(_, _))
            }
            ExprKind::Call { callee, .. } => matches!(&callee.kind,
                ExprKind::MemberAccess { member, .. }
                    if matches!(self.resolve_sym(*member), "get" | "pop" | "first" | "last" | "remove")),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.return_may_borrow(state, sources, then_expr, &mut seen.clone())
                    || self.return_may_borrow(state, sources, else_expr, seen)
            }
            ExprKind::BlockExpr(_) => true,
            _ => false,
        }
    }
}
