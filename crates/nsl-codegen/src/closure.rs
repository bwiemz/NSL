//! Function values.
//!
//! Whatever made it (a lambda, a named or imported function used as a value,
//! a nested `fn`), a function value is a pointer to
//! `{ code, references, owned, captures... }`, and `code` takes the declared
//! parameters and then that pointer. A call therefore never depends on where
//! the value came from. `nsl-runtime/src/closure.rs` describes the words and
//! counts the references.
//!
//! A closure holds a reference of its own on every tensor, function value and
//! tuple it captured (see [`crate::tuple_ownership`]), given up when the
//! closure is freed, so it may be passed, stored or returned.
//!
//! A value with no captures is a static object. A named function's code is a
//! thunk that takes the extra argument and calls it, so that no calling
//! convention has to put up with an argument the callee did not declare.
//! Calls that name a function do not go through a value.

use std::collections::HashSet;

use cranelift_codegen::ir::types as cl_types;
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, UserFuncName, Value};
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{DataDescription, DataId, FuncId, Linkage, Module};

use nsl_ast::expr::{Expr, ExprKind, LambdaParam};
use nsl_ast::operator::BinOp;
use nsl_ast::stmt::{Block, Stmt, StmtKind};
use nsl_ast::visitor::{walk_block, walk_expr, walk_stmt, Visitor};
use nsl_ast::{NodeId, Symbol};
use nsl_semantic::types::Type;

use crate::compiler::{Compiler, PendingLambda};
use crate::context::FuncState;
use crate::dict_lifetime::collect_pattern_syms;
use crate::error::CodegenError;
use crate::tuple_ownership::settled;
use crate::types::{is_block_filled, nsl_type_to_cl, pointer_type};

/// Byte offsets in a function value.
pub(crate) const CODE: i32 = 0;
/// Where in the `owned` word the mask of the parameters the result holds
/// starts; see [`Compiler::hold_if_value_keeps`].
const KEPT_SHIFT: u32 = 16;
const REFERENCES: i32 = 8;
const OWNED: i32 = 16;
const CAPTURES: i32 = 24;

/// What a closure holds a reference on for a capture. The order is the order
/// the captures are laid out in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Held {
    Tensor,
    /// A value of unknown type, if it is a tensor, and 0 if not, in a slot
    /// of its own counted with the tensors. The value itself, which the
    /// body reads, has another. Where the closure's result may be the value,
    /// the slot is 0 and the reference is never given up.
    Handle,
    Function,
    Tuple,
    /// A tuple whose type does not say what is in it: the closure takes a
    /// reference and never gives it up.
    KeptTuple,
    Nothing,
}

fn held(ty: &Type) -> Held {
    match ty.strip_borrow() {
        Type::Optional(inner) => held(inner),
        Type::Function { .. } => Held::Function,
        ty @ Type::Tuple(_) if settled(ty) => Held::Tuple,
        Type::Tuple(_) => Held::KeptTuple,
        ty if ty.is_tensor() => Held::Tensor,
        _ => Held::Nothing,
    }
}

/// Whether the value of `expr` may be what `name` holds, or hold it. An
/// operator's result is new.
fn hands_back(expr: &Expr, name: Symbol) -> bool {
    struct HandsBack {
        name: Symbol,
        found: bool,
    }
    impl Visitor for HandsBack {
        fn visit_expr(&mut self, expr: &Expr) {
            match &expr.kind {
                ExprKind::Ident(name) => self.found |= *name == self.name,
                // `and` and `or` give one of their operands.
                ExprKind::BinaryOp { op: BinOp::And | BinOp::Or, .. } => walk_expr(self, expr),
                ExprKind::BinaryOp { .. } | ExprKind::UnaryOp { .. } => {}
                _ => walk_expr(self, expr),
            }
        }
    }
    let mut scan = HandsBack { name, found: false };
    scan.visit_expr(expr);
    scan.found
}

/// The names a lambda reads that were bound outside it, in the order first
/// read, each with the expression that first reads it. (Names that turn out
/// to be functions or builtins are among them.)
fn free_names(params: &[LambdaParam], body: &Expr) -> Vec<(Symbol, NodeId)> {
    let mut scan = FreeNames {
        scopes: vec![params.iter().map(|p| p.name).collect()],
        seen: HashSet::new(),
        found: Vec::new(),
    };
    scan.visit_expr(body);
    scan.found
}

struct FreeNames {
    /// The names bound inside the lambda, innermost scope last.
    scopes: Vec<HashSet<Symbol>>,
    seen: HashSet<Symbol>,
    found: Vec<(Symbol, NodeId)>,
}

impl FreeNames {
    fn bind(&mut self, pattern: &nsl_ast::pattern::Pattern) {
        if let Some(scope) = self.scopes.last_mut() {
            collect_pattern_syms(pattern, scope);
        }
    }

    fn scoped(&mut self, walk: impl FnOnce(&mut Self)) {
        self.scopes.push(HashSet::new());
        walk(self);
        self.scopes.pop();
    }
}

impl Visitor for FreeNames {
    fn visit_block(&mut self, block: &Block) {
        self.scoped(|this| walk_block(this, block));
    }

    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::VarDecl { pattern, value, .. } => {
                if let Some(value) = value {
                    self.visit_expr(value);
                }
                self.bind(pattern);
            }
            StmtKind::For { pattern, iterable, body } => {
                self.visit_expr(iterable);
                self.scoped(|this| {
                    this.bind(pattern);
                    this.visit_block(body);
                });
            }
            StmtKind::WhileLet { pattern, expr, body } => {
                self.visit_expr(expr);
                self.scoped(|this| {
                    this.bind(pattern);
                    this.visit_block(body);
                });
            }
            StmtKind::Match { subject, arms } => {
                self.visit_expr(subject);
                for arm in arms {
                    self.scoped(|this| {
                        this.bind(&arm.pattern);
                        if let Some(guard) = &arm.guard {
                            this.visit_expr(guard);
                        }
                        this.visit_block(&arm.body);
                    });
                }
            }
            // A nested `fn` captures nothing.
            StmtKind::FnDef(def) => {
                if let Some(scope) = self.scopes.last_mut() {
                    scope.insert(def.name);
                }
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Ident(sym) => {
                if !self.scopes.iter().any(|scope| scope.contains(sym)) && self.seen.insert(*sym) {
                    self.found.push((*sym, expr.id));
                }
            }
            ExprKind::Lambda { params, body } => self.scoped(|this| {
                if let Some(scope) = this.scopes.last_mut() {
                    scope.extend(params.iter().map(|p| p.name));
                }
                this.visit_expr(body);
            }),
            ExprKind::ListComp { element, generators } => self.scoped(|this| {
                for generator in generators {
                    this.visit_expr(&generator.iterable);
                    this.bind(&generator.pattern);
                    for condition in &generator.conditions {
                        this.visit_expr(condition);
                    }
                }
                this.visit_expr(element);
            }),
            _ => walk_expr(self, expr),
        }
    }
}

/// Whether every `return` in a function body returns a lambda written right
/// there, so that a caller holds the only reference to what it gets.
pub(crate) fn returns_new_closures(body: &Block) -> bool {
    struct Returns {
        lambdas: usize,
        others: usize,
    }
    impl Visitor for Returns {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match &stmt.kind {
                StmtKind::Return(value) => {
                    if value.as_ref().is_some_and(is_lambda) {
                        self.lambdas += 1;
                    } else {
                        self.others += 1;
                    }
                }
                StmtKind::FnDef(_) => return,
                _ => {}
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            // A `return` inside a lambda is the lambda's.
            if !matches!(expr.kind, ExprKind::Lambda { .. }) {
                walk_expr(self, expr);
            }
        }
    }
    fn is_lambda(expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Paren(inner) => is_lambda(inner),
            ExprKind::Lambda { .. } => true,
            _ => false,
        }
    }
    let mut returns = Returns { lambdas: 0, others: 0 };
    returns.visit_block(body);
    returns.lambdas > 0 && returns.others == 0
}

impl Compiler<'_> {
    /// Whether `expr` makes a closure that nothing else holds: a lambda, or a
    /// call to a function that only returns lambdas. Used where the closure is
    /// not bound to a name, so that it can be released after its one use.
    pub(crate) fn expr_is_new_closure(&self, state: &FuncState, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Paren(inner) => self.expr_is_new_closure(state, inner),
            ExprKind::Lambda { .. } => true,
            ExprKind::Call { callee, .. } => match &callee.kind {
                ExprKind::Ident(sym) => {
                    !state.live_fn_bindings.contains_key(sym)
                        && self.registry.new_closure_fns.contains(self.resolve_sym(*sym))
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// The outer variables a lambda's body reads: tensors first, then
    /// function values, then tuples, which is how the object's `owned` word
    /// counts them.
    fn lambda_captures(
        &self,
        state: &FuncState,
        params: &[LambdaParam],
        body: &Expr,
    ) -> Vec<(Held, Symbol, cl_types::Type)> {
        let mut captures = Vec::new();
        for (sym, read) in free_names(params, body) {
            let Some(&(_, cl_type)) = state.variables.get(&sym) else {
                continue;
            };
            let mut how = Held::Nothing;
            if cl_type == cl_types::I64 {
                let ty = self.node_type(read);
                how = held(ty);
                // A value of unknown type may be a tensor that its name
                // releases while the closure can still be called.
                if ty.is_indeterminate() {
                    captures.push((Held::Handle, sym, cl_type));
                }
            }
            captures.push((how, sym, cl_type));
        }
        captures.sort_by_key(|&(held, ..)| held);
        captures
    }

    /// For `return |x| ...`, the tensors the returned closure holds its own
    /// reference on: a local among them, one the function owns, can drop the
    /// function's reference.
    pub(crate) fn tensors_held_by_lambda(
        &self,
        state: &FuncState,
        expr: &Expr,
    ) -> Option<HashSet<Symbol>> {
        match &expr.kind {
            ExprKind::Paren(inner) => self.tensors_held_by_lambda(state, inner),
            ExprKind::Lambda { params, body } => Some(
                self.lambda_captures(state, params, body)
                    .into_iter()
                    .filter(|&(held, ..)| held == Held::Tensor)
                    .map(|(_, sym, _)| sym)
                    // The function may have no reference of its own to
                    // what a pattern bound.
                    .filter(|sym| !state.pattern_bound_symbols.contains(sym))
                    .collect(),
            ),
            _ => None,
        }
    }

    pub(crate) fn release_closure(
        &mut self,
        builder: &mut FunctionBuilder,
        value: Value,
    ) -> Result<(), CodegenError> {
        self.compile_call_by_name(builder, "nsl_closure_release", &[value])?;
        Ok(())
    }

    /// The value of a function that has a name.
    pub(crate) fn named_function_value(
        &mut self,
        builder: &mut FunctionBuilder,
        target: FuncId,
    ) -> Result<Value, CodegenError> {
        let data = match self.registry.function_values.get(&target) {
            Some(&data) => data,
            None => {
                let kept = self.function_mask(target);
                let thunk = self.define_thunk(target)?;
                let data = self.define_static_value(thunk, kept)?;
                self.registry.function_values.insert(target, data);
                data
            }
        };
        Ok(self.static_value(builder, data))
    }

    /// The parameters of a named function that its result holds without a
    /// reference of its own: those a direct caller takes one for.
    fn function_mask(&self, target: FuncId) -> u16 {
        if let Some(&kept) = self.registry.nested_masks.get(&target) {
            return kept;
        }
        let names: Vec<&str> = self
            .registry
            .functions
            .iter()
            .filter(|(_, (id, _))| *id == target)
            .map(|(name, _)| name.as_str())
            .collect();
        let params = self.module.declarations().get_function_decl(target).signature.params.len();
        (0..params)
            .filter(|&i| names.iter().any(|name| self.stored_refs.keeps(name, i)))
            .fold(0, |kept, i| kept | crate::stored_refs::mask_bit(i))
    }

    /// Where the result of the function value `function` holds something it
    /// captured and is kept, keep the function value too: it has the only
    /// reference that would go with it.
    pub(crate) fn keep_if_captures_held(
        &mut self,
        builder: &mut FunctionBuilder,
        function: Value,
    ) -> Result<(), CodegenError> {
        let owned = builder
            .ins()
            .load(cl_types::I64, MemFlagsData::trusted(), function, OWNED);
        let bit = i64::from(crate::stored_refs::CAPTURES_HELD) << KEPT_SHIFT;
        let bit = builder.ins().iconst(cl_types::I64, bit);
        let held = builder.ins().band(owned, bit);
        let zero = builder.ins().iconst(cl_types::I64, 0);
        let kept = builder.ins().select(held, function, zero);
        self.compile_call_by_name(builder, "nsl_closure_retain", &[kept])?;
        Ok(())
    }

    /// Before the statement releases its temporaries: where the result of the
    /// function value `function` holds its argument number `index` without a
    /// reference of its own, take one to `value` if it is a tensor.
    pub(crate) fn hold_if_value_keeps(
        &mut self,
        builder: &mut FunctionBuilder,
        function: Value,
        index: usize,
        value: Value,
    ) -> Result<(), CodegenError> {
        if builder.func.dfg.value_type(value) != cl_types::I64 {
            return Ok(());
        }
        let owned = builder
            .ins()
            .load(cl_types::I64, MemFlagsData::trusted(), function, OWNED);
        let bit = i64::from(crate::stored_refs::mask_bit(index)) << KEPT_SHIFT;
        let bit = builder.ins().iconst(cl_types::I64, bit);
        let kept = builder.ins().band(owned, bit);
        let zero = builder.ins().iconst(cl_types::I64, 0);
        let held = builder.ins().select(kept, value, zero);
        self.compile_call_by_name(builder, "nsl_value_retain", &[held])?;
        Ok(())
    }

    fn static_value(&mut self, builder: &mut FunctionBuilder, data: DataId) -> Value {
        let global = self.module.declare_data_in_func(data, builder.func);
        builder.ins().symbol_value(pointer_type(), global)
    }

    /// `{ code, 0, kept }`: a value that is never counted or freed.
    fn define_static_value(&mut self, code: FuncId, kept: u16) -> Result<DataId, CodegenError> {
        let name = format!("__nsl_fn_value_{}", self.next_func_index());
        let data = self
            .module
            .declare_data(&name, Linkage::Local, false, false)
            .map_err(|e| CodegenError::new(format!("failed to declare '{name}': {e}")))?;
        let mut description = DataDescription::new();
        let mut bytes = vec![0; CAPTURES as usize];
        let owned = u64::from(kept) << KEPT_SHIFT;
        bytes[OWNED as usize..CAPTURES as usize].copy_from_slice(&owned.to_le_bytes());
        description.define(bytes.into_boxed_slice());
        description.set_align(8);
        let code = self.module.declare_func_in_data(code, &mut description);
        description.write_function_addr(CODE as u32, code);
        self.module
            .define_data(data, &description)
            .map_err(|e| CodegenError::new(format!("failed to define '{name}': {e}")))?;
        Ok(data)
    }

    /// `thunk(params..., value) = target(params...)`. A target that returns
    /// nothing gives 0, for a caller that does not know it returns nothing.
    fn define_thunk(&mut self, target: FuncId) -> Result<FuncId, CodegenError> {
        let target_sig = self.module.declarations().get_function_decl(target).signature.clone();
        let mut sig = target_sig.clone();
        sig.params.push(AbiParam::new(pointer_type()));
        if sig.returns.is_empty() {
            sig.returns.push(AbiParam::new(cl_types::I64));
        }
        let index = self.next_func_index();
        let name = format!("__nsl_fn_thunk_{index}");
        let thunk = self
            .module
            .declare_function(&name, Linkage::Local, &sig)
            .map_err(|e| CodegenError::new(format!("failed to declare '{name}': {e}")))?;

        let mut ctx = Context::for_function(Function::with_name_signature(
            UserFuncName::user(0, index),
            sig,
        ));
        let mut fn_builder_ctx = FunctionBuilderContext::new();
        {
            let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fn_builder_ctx);
            let entry = builder.create_block();
            builder.append_block_params_for_function_params(entry);
            builder.switch_to_block(entry);
            builder.seal_block(entry);
            let args = builder.block_params(entry)[..target_sig.params.len()].to_vec();
            let target_ref = self.module.declare_func_in_func(target, builder.func);
            let call = builder.ins().call(target_ref, &args);
            let mut results = builder.inst_results(call).to_vec();
            if results.is_empty() {
                results.push(builder.ins().iconst(cl_types::I64, 0));
            }
            builder.ins().return_(&results);
            builder.finalize(self.module.target_config());
        }
        self.record_ir(format_args!("function value thunk '{name}'"), &ctx.func);
        self.module
            .define_function(thunk, &mut ctx)
            .map_err(|e| CodegenError::new(format!("failed to define '{name}': {e}")))?;
        Ok(thunk)
    }

    pub(crate) fn compile_lambda(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        lambda_id: NodeId,
        params: &[LambdaParam],
        body: &Expr,
    ) -> Result<Value, CodegenError> {
        let lambda_name = format!("__nsl_lambda_{}", self.next_func_index());

        let captures = self.lambda_captures(state, params, body);
        // The body would not know the value is a loader, and would read it as
        // the list its type says (`len(loader)` returned garbage).
        if let Some(sym) = captures.iter().map(|c| c.1).find(|sym| state.dataloader_symbols.contains(sym)) {
            return Err(CodegenError::new(format!(
                "a lambda cannot capture the data loader `{}`; use the loader in the function that creates it",
                self.resolve_sym(sym)
            )));
        }

        // Build the Cranelift signature from the checker's Function type —
        // the SAME source every indirect call site lowers from. Hardcoding
        // I64 here (the pre-2026-07-29 behavior) put float parameters in the
        // wrong register class: the call site passed F64 in an XMM register
        // while this function read an integer register — silent wrong values.
        let (checker_params, ret) = match self.node_type(lambda_id).clone() {
            Type::Function { params, ret, .. } => (params, *ret),
            _ => (Vec::new(), self.node_type(body.id).clone()),
        };
        let returns_value = !matches!(ret, Type::Void);
        let mut sig = self.module.make_signature();
        sig.call_conv = self.call_conv;

        let mut param_info = Vec::new();
        for (i, param) in params.iter().enumerate() {
            let cl_type = checker_params
                .get(i)
                .map(nsl_type_to_cl)
                .unwrap_or(cl_types::I64);
            sig.params.push(AbiParam::new(cl_type));
            param_info.push((param.name, cl_type));
        }
        // The value being called.
        sig.params.push(AbiParam::new(pointer_type()));
        // Return type: the checker derives the Function ret from the body, so
        // this matches what indirect call sites expect. Nothing is 0.
        let ret_type = if returns_value { nsl_type_to_cl(&ret) } else { cl_types::I64 };
        sig.returns.push(AbiParam::new(ret_type));

        let func_id = self
            .module
            .declare_function(&lambda_name, Linkage::Local, &sig)
            .map_err(|e| {
                CodegenError::new(format!("failed to declare lambda '{lambda_name}': {e}"))
            })?;
        self.registry.pending_lambdas.push(PendingLambda {
            name: lambda_name,
            func_id,
            sig,
            params: param_info,
            body: body.clone(),
            returns_value,
            captures: captures.iter().map(|&(_, sym, cl_type)| (sym, cl_type)).collect(),
        });

        let kept = self.stored_refs.value_mask(lambda_id);
        if captures.is_empty() {
            let data = self.define_static_value(func_id, kept)?;
            return Ok(self.static_value(builder, data));
        }

        let size = CAPTURES as i64 + 8 * captures.len() as i64;
        let size = builder.ins().iconst(cl_types::I64, size);
        let closure = self.compile_call_by_name(builder, "nsl_alloc", &[size])?;
        let func_ref = self.module.declare_func_in_func(func_id, builder.func);
        let code = builder.ins().func_addr(pointer_type(), func_ref);
        builder.ins().store(MemFlagsData::trusted(), code, closure, CODE);
        let one = builder.ins().iconst(cl_types::I64, 1);
        builder.ins().store(MemFlagsData::trusted(), one, closure, REFERENCES);
        let count = |of: Held| captures.iter().filter(|c| c.0 == of).count() as i64;
        let owned = (count(Held::Tensor) + count(Held::Handle))
            | (i64::from(kept) << KEPT_SHIFT)
            | (count(Held::Function) << 32)
            | (count(Held::Tuple) << 48);
        let owned = builder.ins().iconst(cl_types::I64, owned);
        builder.ins().store(MemFlagsData::trusted(), owned, closure, OWNED);

        for (i, &(held, sym, _)) in captures.iter().enumerate() {
            let (var, _) = state.variables[&sym];
            let mut value = builder.use_var(var);
            if held == Held::Handle {
                // A result typed as a tensor is returned with a reference
                // of its own.
                if self.node_type(body.id).holds_handles() && hands_back(body, sym) {
                    // What the closure hands back may be this, and may
                    // outlive it: a reference that is never given up.
                    self.compile_call_by_name(builder, "nsl_value_retain", &[value])?;
                    value = builder.ins().iconst(cl_types::I64, 0);
                } else {
                    value = self.compile_call_by_name(builder, "nsl_value_handle", &[value])?;
                }
            }
            // Stored and loaded with the variable's own type.
            let offset = CAPTURES + 8 * i as i32;
            builder.ins().store(MemFlagsData::trusted(), value, closure, offset);
            // The closure keeps what it captured alive: the name may be
            // rebound, or go out of scope, while the closure can be called.
            let retain = match held {
                // Neither this nor the closure's release does anything to 0.
                Held::Tensor | Held::Handle => "nsl_tensor_retain",
                Held::Function => "nsl_closure_retain",
                Held::Tuple | Held::KeptTuple => "nsl_tuple_retain",
                Held::Nothing => continue,
            };
            self.compile_call_by_name(builder, retain, &[value])?;
        }
        Ok(closure)
    }

    /// A lambda's body is compiled after the function that makes it. It
    /// returns as a function does: the caller owns a tensor it is given.
    pub(crate) fn compile_lambda_body(
        &mut self,
        lambda: &PendingLambda,
    ) -> Result<(), CodegenError> {
        let mut ctx = Context::for_function(Function::with_name_signature(
            UserFuncName::user(0, self.next_func_index()),
            lambda.sig.clone(),
        ));
        let mut fn_builder_ctx = FunctionBuilderContext::new();

        {
            let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fn_builder_ctx);
            let mut state = FuncState::new();

            let entry = builder.create_block();
            builder.append_block_params_for_function_params(entry);
            builder.switch_to_block(entry);
            builder.seal_block(entry);
            state.current_block = Some(entry);

            let mut bound: Vec<(Symbol, cl_types::Type, Value)> = lambda
                .params
                .iter()
                .enumerate()
                .map(|(i, &(sym, cl_type))| (sym, cl_type, builder.block_params(entry)[i]))
                .collect();
            let closure = builder.block_params(entry)[lambda.params.len()];
            // A name with a handle has two slots; the value's comes last.
            for (i, &(sym, cl_type)) in lambda.captures.iter().enumerate() {
                let offset = CAPTURES + 8 * i as i32;
                let value = builder.ins().load(cl_type, MemFlagsData::trusted(), closure, offset);
                bound.push((sym, cl_type, value));
            }
            // Parameters belong to the caller and captures to the closure:
            // the body borrows both.
            for (sym, cl_type, value) in bound {
                let var = builder.declare_var(cl_type);
                builder.def_var(var, value);
                state.variables.insert(sym, (var, cl_type));
                state.param_symbols.insert(sym);
                state.register_fn_binding(sym);
            }

            let body = lambda.body.clone();
            let stmt = Stmt {
                span: body.span,
                id: NodeId(u32::MAX),
                kind: if lambda.returns_value {
                    StmtKind::Return(Some(body))
                } else {
                    StmtKind::Expr(body)
                },
            };
            self.compile_stmt(&mut builder, &mut state, &stmt)?;

            let current = state.current_block.unwrap_or(entry);
            if !is_block_filled(&builder, current) {
                self.free_tensor_temporaries(&mut builder, &mut state, None);
                self.free_linear_consumes(&mut builder, &mut state, None);
                self.emit_return_local_sweep(&mut builder, &mut state);
                let nothing = builder.ins().iconst(cl_types::I64, 0);
                builder.ins().return_(&[nothing]);
            }
            builder.finalize(self.module.target_config());
        }

        self.record_ir(format_args!("lambda '{}'", lambda.name), &ctx.func);

        self.module
            .define_function(lambda.func_id, &mut ctx)
            .map_err(|e| {
                CodegenError::new(format!("failed to define lambda '{}': {e}", lambda.name))
            })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(source: &str) -> (Vec<Stmt>, nsl_lexer::Interner) {
        let mut interner = nsl_lexer::Interner::new();
        let (tokens, errors) = nsl_lexer::tokenize(source, nsl_errors::FileId(0), &mut interner);
        assert!(errors.is_empty(), "{errors:?}");
        let parsed = nsl_parser::parse(&tokens, &mut interner);
        assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
        (parsed.module.stmts, interner)
    }

    fn free_in(source: &str) -> Vec<String> {
        let (stmts, interner) = parse(source);
        let StmtKind::VarDecl { value: Some(value), .. } = &stmts[0].kind else {
            panic!("expected a let");
        };
        let ExprKind::Lambda { params, body } = &value.kind else {
            panic!("expected a lambda");
        };
        free_names(params, body)
            .into_iter()
            .map(|(sym, _)| interner.resolve(sym.0).unwrap().to_string())
            .collect()
    }

    #[test]
    fn a_name_bound_inside_the_lambda_is_not_captured() {
        assert_eq!(free_in("let f = |x| x + a + a + b\n"), ["a", "b"]);
        assert_eq!(free_in("let f = |a, b| a + b\n"), [""; 0]);
        assert_eq!(free_in("let f = |x| |y| x + y + z\n"), ["z"]);
        assert_eq!(
            free_in("let f = |x| [i * k for i in range(x) if i > lo]\n"),
            ["range", "lo", "k"]
        );
        // The iterable is read before the name it binds exists.
        assert_eq!(free_in("let f = |x| [i for i in i]\n"), ["i"]);
    }

    #[test]
    fn a_factory_returns_only_lambdas() {
        let factory = |body: &str| {
            let (stmts, _) = parse(&format!("fn f(x):\n{body}"));
            let StmtKind::FnDef(def) = &stmts[0].kind else {
                panic!("expected a fn");
            };
            returns_new_closures(&def.body)
        };
        assert!(factory("    return |y| y + x\n"));
        assert!(factory("    if x:\n        return (|y| y)\n    return |y| y + x\n"));
        assert!(!factory("    if x:\n        return x\n    return |y| y + x\n"));
        assert!(!factory("    let g = |y| y\n    return g\n"));
        assert!(!factory("    print(x)\n"));
        // A nested function's returns are its own.
        assert!(factory("    fn g():\n        return 1\n    return |y| y + g()\n"));
    }
}
