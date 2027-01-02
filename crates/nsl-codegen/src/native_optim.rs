//! Native kernels in place of the standard library's optimizer steps.
//!
//! `stdlib/nsl/optim/{adam,adamw,sgd}.nsl` write each step as tensor
//! expressions, one allocation per operator. `nsl-runtime/src/optim_step.rs`
//! computes the same values in one pass, in place.
//!
//! The call to a kernel goes at the top of the step function, and only when
//! that function's module is exactly the program the kernel implements, which
//! is written out below. A step edited in the standard library, or a copy with
//! a different formula, no longer matches and is compiled as written. Matching
//! ignores what cannot change a result: comments, blank lines and the
//! function's name (the loader renames a standard-library function the program
//! has a namesake of).
//!
//! The kernel decides on each call whether it can take the operands. When it
//! cannot (a GPU or bf16 tensor, a strided gradient, a recording tape, ...),
//! the body below the call runs.

use std::fmt::Write;
use std::sync::OnceLock;

use cranelift_codegen::ir::{Block, InstBuilder};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;
use nsl_ast::arena::{AstArena, ExprId, StmtId};
use nsl_ast::expr::ExprKind;
use nsl_ast::operator::AssignOp;
use nsl_ast::pattern::PatternKind;
use nsl_ast::stmt::StmtKind;
use nsl_ast::types::TypeExprKind;
use nsl_ast::Symbol;
use nsl_lexer::Interner;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;

/// `adam_step` and `adamw_step`, which have the same body.
const ADAM_STEP: &str = r#"
fn adam_step(param: Tensor, gradient: Tensor, m: Tensor, v: Tensor, lr: float, beta1: float, beta2: float, eps: float, weight_decay: float, t: float):
    copy_data(m, beta1 * m + (1.0 - beta1) * gradient)
    copy_data(v, beta2 * v + (1.0 - beta2) * gradient * gradient)
    let m_hat = m * (1.0 / (1.0 - beta1 ** t))
    let v_hat = v * (1.0 / (1.0 - beta2 ** t))
    let step_update = lr * m_hat / (sqrt(v_hat) + eps)
    if weight_decay > 0.0:
        copy_data(param, param * (1.0 - lr * weight_decay) - step_update)
    else:
        copy_data(param, param - step_update)
"#;

const SGD_STEP: &str = r#"
fn sgd_step(param: Tensor, gradient: Tensor, velocity: Tensor, lr: float, momentum: float, dampening: float, weight_decay: float, nesterov: bool):
    copy_data(velocity, momentum * velocity + (1.0 - dampening) * gradient)
    let update = velocity
    if nesterov:
        update = gradient + momentum * velocity
    if weight_decay > 0.0:
        copy_data(param, param * (1.0 - lr * weight_decay) - lr * update)
    else:
        copy_data(param, param - lr * update)
"#;

/// Each program with the runtime function that computes it.
const KERNELS: [(&str, &str); 2] =
    [(ADAM_STEP, "nsl_optim_adam_step"), (SGD_STEP, "nsl_optim_sgd_step")];

/// The runtime kernel that computes the step `module` defines, if one does.
pub(crate) fn kernel_for(arena: &AstArena, module: &[StmtId], interner: &Interner) -> Option<&'static str> {
    static CANONICAL: OnceLock<Vec<(Option<String>, &str)>> = OnceLock::new();
    let written = render(arena, module, interner)?;
    let canonical = CANONICAL.get_or_init(|| {
        KERNELS
            .iter()
            .map(|&(source, kernel)| {
                let mut interner = Interner::new();
                let (tokens, _) = nsl_lexer::tokenize(source, nsl_errors::FileId(0), &mut interner);
                let module = nsl_parser::parse(&tokens, &mut interner).module;
                (render(&module.arena, module.stmts(), &interner), kernel)
            })
            .collect()
    });
    canonical
        .iter()
        .find(|(program, _)| program.as_deref() == Some(written.as_str()))
        .map(|&(_, kernel)| kernel)
}

/// A spelling of a one-function module without its spans, comments and
/// function name: two modules with the same spelling are the same program.
///
/// Only the constructs the programs above use are spelled. Anything else gives
/// `None`, which matches nothing.
fn render(arena: &AstArena, module: &[StmtId], interner: &Interner) -> Option<String> {
    let [stmt] = module else {
        return None;
    };
    let StmtKind::FnDef(function) = *arena.stmt_kind(*stmt) else {
        return None;
    };
    if function.return_type.is_some() {
        return None;
    }
    let mut spelling = Spelling { arena, interner, out: String::new() };
    for param in arena.params(function.params) {
        let TypeExprKind::Named(ty) = *arena.type_kind(param.type_ann?) else {
            return None;
        };
        if param.default.is_some() || param.is_variadic {
            return None;
        }
        spelling.name(param.name)?;
        spelling.out.push(':');
        spelling.name(ty)?;
        spelling.out.push(',');
    }
    spelling.block(arena.stmts(function.body.stmts))?;
    Some(spelling.out)
}

struct Spelling<'a> {
    arena: &'a AstArena,
    interner: &'a Interner,
    out: String,
}

impl Spelling<'_> {
    fn name(&mut self, symbol: Symbol) -> Option<()> {
        self.out.push_str(self.interner.resolve(symbol.0)?);
        Some(())
    }

    fn block(&mut self, stmts: &[StmtId]) -> Option<()> {
        self.out.push('{');
        for &stmt in stmts {
            self.stmt(stmt)?;
            self.out.push(';');
        }
        self.out.push('}');
        Some(())
    }

    fn stmt(&mut self, stmt: StmtId) -> Option<()> {
        match *self.arena.stmt_kind(stmt) {
            StmtKind::Expr(expr) => self.expr(expr)?,
            StmtKind::VarDecl { is_const: false, pattern, type_ann: None, value: Some(value) } => {
                let PatternKind::Ident(symbol) = *self.arena.pattern_kind(pattern) else {
                    return None;
                };
                self.out.push_str("let ");
                self.name(symbol)?;
                self.out.push('=');
                self.expr(value)?;
            }
            StmtKind::Assign { target, op: AssignOp::Assign, value } => {
                self.expr(target)?;
                self.out.push('=');
                self.expr(value)?;
            }
            StmtKind::If { condition, then_block, elif_clauses, else_block }
                if elif_clauses.is_empty() =>
            {
                self.out.push_str("if ");
                self.expr(condition)?;
                self.block(self.arena.stmts(then_block.stmts))?;
                if let Some(block) = else_block {
                    self.out.push_str("else");
                    self.block(self.arena.stmts(block.stmts))?;
                }
            }
            _ => return None,
        }
        Some(())
    }

    fn expr(&mut self, expr: ExprId) -> Option<()> {
        match *self.arena.expr_kind(expr) {
            ExprKind::Ident(symbol) => self.name(symbol)?,
            // The bits, so that no two literals share a spelling.
            ExprKind::FloatLiteral(x) => write!(self.out, "#{:x}", x.to_bits()).ok()?,
            ExprKind::BinaryOp { left, op, right } => {
                self.out.push('(');
                self.expr(left)?;
                write!(self.out, " {op:?} ").ok()?;
                self.expr(right)?;
                self.out.push(')');
            }
            ExprKind::Paren(inner) => {
                self.out.push_str("p(");
                self.expr(inner)?;
                self.out.push(')');
            }
            ExprKind::Call { callee, args } => {
                self.expr(callee)?;
                self.out.push('[');
                for arg in self.arena.args(args) {
                    if arg.name.is_some() {
                        return None;
                    }
                    self.expr(arg.value)?;
                    self.out.push(',');
                }
                self.out.push(']');
            }
            _ => return None,
        }
        Some(())
    }
}

impl Compiler<'_> {
    /// The kernel for a library module about to be compiled, unless the build
    /// asked to see every tensor op: a trace of them, or the plain reference
    /// path an optimised build is compared against.
    pub(crate) fn native_step_kernel(&self, module: &[StmtId]) -> Option<&'static str> {
        let diagnostics = &self.compile_options.diagnostics;
        if diagnostics.trace_ops || diagnostics.training_reference || diagnostics.debug_training {
            return None;
        }
        kernel_for(&self.arena, module, self.interner)
    }

    /// At a step function's entry, hand its arguments to the kernel and return
    /// if the kernel took them. The body is compiled after this, for when it
    /// did not.
    pub(crate) fn emit_native_step(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        entry: Block,
        kernel: &str,
    ) -> Result<(), CodegenError> {
        let args = builder.block_params(entry).to_vec();
        // The runtime's function, never one of the program's by that name.
        let (func_id, _) = self.registry.runtime_fns.get(kernel).ok_or_else(|| {
            CodegenError::new(format!("runtime function '{kernel}' is not declared"))
        })?;
        let func_ref = self.module.declare_func_in_func(*func_id, builder.func);
        let call = builder.ins().call(func_ref, &args);
        let handled = builder.inst_results(call)[0];
        let done = builder.create_block();
        let body = builder.create_block();
        builder.ins().brif(handled, done, &[], body, &[]);
        builder.switch_to_block(done);
        builder.seal_block(done);
        builder.ins().return_(&[]);
        builder.switch_to_block(body);
        builder.seal_block(body);
        state.current_block = Some(body);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kernel(source: &str) -> Option<&'static str> {
        let mut interner = Interner::new();
        let (tokens, errors) = nsl_lexer::tokenize(source, nsl_errors::FileId(0), &mut interner);
        assert!(errors.is_empty(), "{errors:?}");
        let parsed = nsl_parser::parse(&tokens, &mut interner);
        assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
        kernel_for(&parsed.module.arena, parsed.module.stmts(), &interner)
    }

    fn stdlib(name: &str) -> String {
        let path = format!("{}/../../stdlib/nsl/optim/{name}.nsl", env!("CARGO_MANIFEST_DIR"));
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
    }

    /// A change to one of these files has to reach the kernel and the program
    /// written out above, or the step goes back to being a chain of ops.
    #[test]
    fn the_shipped_steps_are_the_programs_the_kernels_implement() {
        assert_eq!(kernel(&stdlib("adam")), Some("nsl_optim_adam_step"));
        assert_eq!(kernel(&stdlib("adamw")), Some("nsl_optim_adam_step"));
        assert_eq!(kernel(&stdlib("sgd")), Some("nsl_optim_sgd_step"));
        for other in ["lion", "muon", "soap", "schedulers"] {
            assert_eq!(kernel(&stdlib(other)), None, "{other}");
        }
    }

    #[test]
    fn comments_blank_lines_and_the_function_name_do_not_matter() {
        let renamed = SGD_STEP.replace("fn sgd_step", "## A copy.\nfn nsl_optim_sgd__sgd_step");
        let spaced = renamed.replace("    let update", "\n    # the step\n    let update");
        assert_eq!(kernel(&spaced), Some("nsl_optim_sgd_step"));
    }

    #[test]
    fn any_other_program_is_left_as_written() {
        // Each edit can change what the function computes, or what it is
        // called with.
        let adam_edits = [
            ("(1.0 - beta1) * gradient)", "(1.0 - beta1) * gradient * 1.0)"),
            ("sqrt(v_hat) + eps", "sqrt(v_hat + eps)"),
            ("weight_decay > 0.0", "weight_decay >= 0.0"),
            ("param * (1.0 - lr * weight_decay) - step_update", "(param - step_update) * (1.0 - lr * weight_decay)"),
            ("copy_data(param, param - step_update)", "copy_data(param, param)"),
            ("m: Tensor, v: Tensor", "v: Tensor, m: Tensor"),
            ("t: float", "t: int"),
            ("t: float", "t: float = 1.0"),
            ("param: Tensor", "param"),
            ("):\n", ") -> float:\n"),
            ("sqrt(v_hat)", "abs(v_hat)"),
            ("let m_hat = m *", "let m_hat: Tensor = m *"),
            ("lr * m_hat", "m_hat * lr"),
        ];
        for (from, to) in adam_edits {
            assert!(ADAM_STEP.contains(from), "{from}");
            assert_eq!(kernel(&ADAM_STEP.replacen(from, to, 1)), None, "{from} -> {to}");
        }
        let extra = format!("{ADAM_STEP}    print(t)\n");
        assert_eq!(kernel(&extra), None, "one more statement");
        // Another definition in the module could give `sqrt` or `copy_data`
        // a new meaning.
        let shadowing = format!("fn sqrt(x: Tensor) -> Tensor:\n    return x\n{ADAM_STEP}");
        assert_eq!(kernel(&shadowing), None, "a second function");
        let importing = format!("from helpers import sqrt\n{ADAM_STEP}");
        assert_eq!(kernel(&importing), None, "an import");
        let decorated = ADAM_STEP.replace("fn adam_step", "@no_grad\nfn adam_step");
        assert_eq!(kernel(&decorated), None, "a decorator");
    }
}
