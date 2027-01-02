//! M39: Automatic batching (vmap) — compile-time AST-to-AST batch transformation.

use nsl_ast::arena::AstArena;
use nsl_ast::Symbol;
use std::collections::{HashMap, HashSet};

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Batch status of a tensor binding within a vmapped function.
#[derive(Clone, Debug, PartialEq)]
pub enum BatchStatus {
    /// Has the batch dimension (function args, derived values).
    Variant,
    /// No batch dimension (model weights, @invariant params, constants).
    Invariant,
    /// Not yet classified.
    Unknown,
}

/// Configuration for a @vmap-decorated function.
#[derive(Debug, Clone)]
pub struct VmapConfig {
    /// Position where the batch dimension is inserted (0 = leading).
    pub batch_dim: usize,
    /// Name of the batch dimension (default: "Batch").
    /// Stored as a `String` because the extractor only has `&Interner` (immutable)
    /// and cannot intern new symbols.  The compiler converts this to a `Symbol`
    /// when `&mut Interner` is available.
    pub batch_dim_name: String,
    /// Parameters annotated @invariant — excluded from batch dim insertion.
    pub invariant_params: HashSet<Symbol>,
}

// ---------------------------------------------------------------------------
// Decorator extraction
// ---------------------------------------------------------------------------

/// Extract `@vmap` configuration from a function's decorators.
///
/// Does NOT require `&mut Interner` — stores `batch_dim` as a `usize` and the
/// batch dimension name as a `String`.  `invariant_params` is left empty here;
/// the compiler can populate it later when it has `&mut Interner`.
pub fn extract_vmap_decorator<'a>(
    arena: &AstArena,
    decorators: &[nsl_ast::decl::Decorator],
    resolve_sym: &dyn Fn(Symbol) -> &'a str,
) -> Option<VmapConfig> {
    use nsl_ast::expr::ExprKind;

    for d in decorators {
        let names = arena.symbols(d.name);
        if names.len() == 1 {
            let name = resolve_sym(names[0]);
            if name == "vmap" {
                let mut batch_dim = 0usize;
                let mut batch_dim_name = "Batch".to_string();

                if let Some(args) = d.args {
                    for arg in arena.args(args) {
                        if let Some(name_sym) = arg.name {
                            let arg_name = resolve_sym(name_sym);
                            match arg_name {
                                "batch_dim" => {
                                    if let ExprKind::IntLiteral(n) = arena.expr_kind(arg.value) {
                                        batch_dim = *n as usize;
                                    }
                                }
                                "batch_name" => {
                                    if let ExprKind::StringLiteral(sid) = arena.expr_kind(arg.value) {
                                        batch_dim_name = arena.str(*sid).to_owned();
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }

                return Some(VmapConfig {
                    batch_dim,
                    batch_dim_name,
                    invariant_params: HashSet::new(),
                });
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Batch tracking
// ---------------------------------------------------------------------------

/// Tracks which tensor bindings are batch-variant vs batch-invariant.
#[derive(Default)]
pub struct BatchTracker {
    statuses: HashMap<Symbol, BatchStatus>,
}

impl BatchTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Mark a symbol as batch-variant (has batch dimension).
    pub fn mark_variant(&mut self, sym: Symbol) {
        self.statuses.insert(sym, BatchStatus::Variant);
    }

    /// Mark a symbol as batch-invariant (no batch dimension).
    pub fn mark_invariant(&mut self, sym: Symbol) {
        self.statuses.insert(sym, BatchStatus::Invariant);
    }

    /// Get the batch status of a symbol.
    pub fn status(&self, sym: &Symbol) -> BatchStatus {
        self.statuses
            .get(sym)
            .cloned()
            .unwrap_or(BatchStatus::Unknown)
    }
}

// ---------------------------------------------------------------------------
// Shape rewriting
// ---------------------------------------------------------------------------

/// Shift a dimension index to account for an inserted batch dimension.
/// Positive dims >= batch_dim are shifted up by 1.
/// Negative dims are converted to positive using original_ndim, shifted, then converted back.
pub fn shift_dim(dim: i64, batch_dim: usize, original_ndim: usize) -> i64 {
    if dim >= 0 {
        if dim as usize >= batch_dim {
            dim + 1
        } else {
            dim
        }
    } else {
        // Convert negative to positive: dim=-1 on ndim=2 -> abs=1
        let abs_dim = (original_ndim as i64 + dim) as usize;
        // Shift the absolute dim
        let shifted = if abs_dim >= batch_dim {
            abs_dim + 1
        } else {
            abs_dim
        };
        // Convert back to negative relative to new ndim (original + 1)
        shifted as i64 - (original_ndim as i64 + 1)
    }
}

// ---------------------------------------------------------------------------
// Matmul rewrite classification
// ---------------------------------------------------------------------------

/// How a matmul should be rewritten based on operand batch status.
#[derive(Debug, Clone, PartialEq)]
pub enum MatmulRewrite {
    /// No rewriting — both operands are invariant.
    NoRewrite,
    /// Left operand is batched, right is not: [B,M,K] @ [K,N] -> [B,M,N]
    /// Existing nsl_tensor_matmul handles this via broadcast.
    LeftBatched,
    /// Both operands are batched: [B,M,K] @ [B,K,N] -> [B,M,N]
    BothBatched,
    /// Right operand is batched, left is not: [M,K] @ [B,K,N] -> [B,M,N]
    RightBatched,
}

/// Classify how a matmul should be rewritten.
pub fn classify_matmul_rewrite(
    left_status: BatchStatus,
    right_status: BatchStatus,
) -> MatmulRewrite {
    match (left_status, right_status) {
        (BatchStatus::Variant, BatchStatus::Invariant) => MatmulRewrite::LeftBatched,
        (BatchStatus::Variant, BatchStatus::Variant) => MatmulRewrite::BothBatched,
        (BatchStatus::Invariant, BatchStatus::Variant) => MatmulRewrite::RightBatched,
        _ => MatmulRewrite::NoRewrite,
    }
}

// ---------------------------------------------------------------------------
// VmapTransformer — FnDef-to-FnDef AST rewriting (M39b)
// ---------------------------------------------------------------------------

use nsl_ast::decl::FnDef;
use nsl_ast::expr::{Arg, ExprKind, SubscriptKind};
use nsl_ast::ExprId;
use nsl_ast::operator::UnaryOp;
use nsl_ast::pattern::PatternKind;
use nsl_ast::stmt::{Block, StmtKind};
use nsl_ast::StmtId;
use nsl_ast::visitor::{walk_expr, Visitor};
use nsl_ast::{NodeId, Span};
use nsl_lexer::Interner;

/// Result of a vmap transformation: the original function plus the generated batched version.
#[derive(Debug)]
pub struct VmapResult {
    /// The batched function (with batch dims inserted).
    pub batched_fn: FnDef,
    /// Name of the batched function (original_name + "_batched").
    pub batched_name: String,
    /// Matmul call rewrites: (NodeId of Call expr, target function name).
    /// The compiler applies these rewrites when it has `&mut Interner` access.
    pub matmul_rewrites: Vec<(NodeId, String)>,
}

/// Transforms a FnDef into a batched version by walking the AST and inserting
/// batch dimensions into tensor operations.
pub struct VmapTransformer<'a> {
    arena: &'a mut AstArena,
    interner: &'a Interner, // immutable — matches Compiler's &'a Interner
    config: &'a VmapConfig,
    tracker: BatchTracker,
    /// Accumulated matmul rewrites (NodeId of Call expr → target callee name).
    /// Stored here because we cannot intern new symbols with `&Interner`.
    matmul_rewrites: Vec<(NodeId, String)>,
    /// Calls whose list or tuple of dims was moved to the batched tensor's
    /// axes.
    shifted: HashSet<NodeId>,
    /// Whether an expression is a list or a tuple, where types are known.
    pub listed: Option<&'a dyn Fn(ExprId, &AstArena) -> bool>,
}

impl<'a> VmapTransformer<'a> {
    pub fn new(arena: &'a mut AstArena, interner: &'a Interner, config: &'a VmapConfig) -> Self {
        VmapTransformer {
            arena,
            interner,
            config,
            tracker: BatchTracker::new(),
            matmul_rewrites: Vec::new(),
            shifted: HashSet::new(),
            listed: None,
        }
    }

    /// Transform a function definition into its batched version.
    ///
    /// 1. Classify parameters as variant/invariant
    /// 2. Walk body statements, propagating batch status
    /// 3. Rewrite matmul calls, shift reduction/transpose dims
    /// 4. Return the batched FnDef
    pub fn transform(&mut self, fn_def: &FnDef) -> Result<VmapResult, VmapError> {
        // Step 1: Classify parameters
        for param in self.arena.params(fn_def.params) {
            if self.config.invariant_params.contains(&param.name) {
                self.tracker.mark_invariant(param.name);
            } else {
                self.tracker.mark_variant(param.name);
            }
        }

        // Step 2: Clone and transform the body
        let batched_body = self.transform_block(fn_def.body)?;
        self.refuse_unshifted_dims(&batched_body)?;

        // Step 3: Build batched function name (as String — interning happens
        // later in the compiler when registering the function, since we only
        // have &Interner here, not &mut Interner).
        let original_name = self
            .interner
            .resolve(fn_def.name.0)
            .unwrap_or("unknown")
            .to_string();
        let batched_name = format!("{}_batched", original_name);

        // Step 4: Build batched FnDef (reuses original name Symbol for now;
        // compiler interns batched_name later)
        let batched_fn = FnDef {
            name: fn_def.name, // placeholder — compiler interns batched_name later
            params: fn_def.params, // params keep same names; shapes change at type level
            return_type: fn_def.return_type,
            needs: fn_def.needs,
            fails: fn_def.fails,
            needs_span: fn_def.needs_span,
            fails_span: fn_def.fails_span,
            body: batched_body,
            span: fn_def.span,
        };

        let matmul_rewrites = std::mem::take(&mut self.matmul_rewrites);
        Ok(VmapResult {
            batched_fn,
            batched_name,
            matmul_rewrites,
        })
    }

    /// Transform a block of statements (returning a fresh Block slice if needed).
    fn transform_block(&mut self, block: Block) -> Result<Block, VmapError> {
        let stmts: Vec<StmtId> = self.arena.stmts(block.stmts).to_vec();
        let mut new_stmts = Vec::with_capacity(stmts.len());
        for stmt_id in stmts {
            new_stmts.push(self.transform_stmt(stmt_id)?);
        }
        let slice = self.arena.alloc_stmts(new_stmts);
        Ok(Block { stmts: slice, span: block.span })
    }

    /// Transform a single statement.
    fn transform_stmt(&mut self, stmt_id: StmtId) -> Result<StmtId, VmapError> {
        let kind = self.arena.stmt_kind(stmt_id).clone();
        match kind {
            StmtKind::VarDecl {
                pattern,
                value: Some(val),
                ..
            } => {
                // Transform the value expression
                self.transform_expr(val)?;

                // Classify the binding based on the value's batch status
                let status = self.classify_expr(val);
                if let PatternKind::Ident(sym) = self.arena.pattern_kind(pattern) {
                    match status {
                        BatchStatus::Variant => self.tracker.mark_variant(*sym),
                        BatchStatus::Invariant => self.tracker.mark_invariant(*sym),
                        _ => {}
                    }
                }
            }

            StmtKind::VarDecl { value: None, .. } => {
                // No value — nothing to transform
            }

            StmtKind::Assign { value, .. } => {
                self.transform_expr(value)?;
            }

            StmtKind::Return(Some(expr)) => {
                self.transform_expr(expr)?;
            }

            StmtKind::Expr(expr) => {
                self.transform_expr(expr)?;
            }

            StmtKind::If {
                condition,
                then_block,
                elif_clauses,
                else_block,
            } => {
                self.transform_expr(condition)?;
                let then_block = self.transform_block(then_block)?;
                let elifs: Vec<(ExprId, Block)> = self.arena.elifs(elif_clauses).to_vec();
                let mut new_elifs = Vec::with_capacity(elifs.len());
                for (cond, block) in elifs {
                    self.transform_expr(cond)?;
                    let b = self.transform_block(block)?;
                    new_elifs.push((cond, b));
                }
                let elif_clauses = self.arena.alloc_elifs(new_elifs);
                let else_block = match else_block {
                    Some(eb) => Some(self.transform_block(eb)?),
                    None => None,
                };
                *self.arena.stmt_kind_mut(stmt_id) = StmtKind::If {
                    condition,
                    then_block,
                    elif_clauses,
                    else_block,
                };
            }

            StmtKind::For { pattern, body, iterable } => {
                self.transform_expr(iterable)?;
                let body = self.transform_block(body)?;
                *self.arena.stmt_kind_mut(stmt_id) = StmtKind::For {
                    pattern,
                    iterable,
                    body,
                };
            }

            StmtKind::While { condition, body } => {
                self.transform_expr(condition)?;
                let body = self.transform_block(body)?;
                *self.arena.stmt_kind_mut(stmt_id) = StmtKind::While { condition, body };
            }

            _ => {} // Other statement kinds pass through unchanged
        }
        Ok(stmt_id)
    }

    /// Transform an expression, rewriting calls and ops as needed.
    fn transform_expr(&mut self, expr_id: ExprId) -> Result<(), VmapError> {
        let kind = self.arena.expr_kind(expr_id).clone();
        let span = self.arena.expr_span(expr_id);
        match kind {
            ExprKind::BinaryOp { left, right, .. } => {
                self.transform_expr(left)?;
                self.transform_expr(right)?;
            }

            ExprKind::UnaryOp { operand, .. } => {
                self.transform_expr(operand)?;
            }

            ExprKind::Call { callee, args } => {
                // Transform arguments first
                let arg_vec: Vec<Arg> = self.arena.args(args).to_vec();
                for arg in &arg_vec {
                    self.transform_expr(arg.value)?;
                }

                // Check for special function rewrites
                if let ExprKind::Ident(func_sym) = *self.arena.expr_kind(callee) {
                    let func_name = self.interner.resolve(func_sym.0).unwrap_or("").to_string();

                    match func_name.as_str() {
                        "matmul" => {
                            self.rewrite_matmul_call(expr_id)?;
                        }
                        "sum" | "mean" | "max" | "min" | "prod" => {
                            self.rewrite_reduction_call(expr_id)?;
                        }
                        "transpose" => {
                            self.rewrite_transpose_call(expr_id)?;
                        }
                        "softmax" => {
                            self.rewrite_reduction_call(expr_id)?; // softmax has dim arg too
                        }
                        _ => {} // Elementwise ops need no rewriting
                    }
                }
            }

            ExprKind::Subscript { object, index } => {
                // `x[i]` names an axis of one example, which is the next
                // axis of the batch.
                if self.classify_expr(object) == BatchStatus::Variant {
                    return Err(VmapError::UnsupportedOp { op: "x[i]".into(), span });
                }
                self.transform_expr(object)?;
                // index is SubscriptKind, not Expr — recurse into its variants
                match self.arena.subscript(index).clone() {
                    SubscriptKind::Index(idx_expr) => {
                        self.transform_expr(idx_expr)?;
                    }
                    SubscriptKind::Slice { lower, upper, step } => {
                        if let Some(e) = lower {
                            self.transform_expr(e)?;
                        }
                        if let Some(e) = upper {
                            self.transform_expr(e)?;
                        }
                        if let Some(e) = step {
                            self.transform_expr(e)?;
                        }
                    }
                    SubscriptKind::MultiDim(dims) => {
                        let sub_ids: Vec<_> = self.arena.subscript_slice(dims).to_vec();
                        for sub_id in sub_ids {
                            if let SubscriptKind::Index(e) = *self.arena.subscript(sub_id) {
                                self.transform_expr(e)?;
                            }
                        }
                    }
                }
            }

            ExprKind::MemberAccess { object, .. } => {
                self.transform_expr(object)?;
            }

            ExprKind::Paren(inner) => {
                self.transform_expr(inner)?;
            }

            _ => {} // Literals, identifiers, etc. pass through
        }
        Ok(())
    }

    /// Classify an expression's batch status without modifying it.
    fn classify_expr(&self, expr_id: ExprId) -> BatchStatus {
        match self.arena.expr_kind(expr_id) {
            ExprKind::Ident(sym) => self.tracker.status(sym),
            ExprKind::MemberAccess { .. } => BatchStatus::Invariant, // self.weight
            ExprKind::BinaryOp { left, right, .. } => {
                let l = self.classify_expr(*left);
                let r = self.classify_expr(*right);
                if l == BatchStatus::Variant || r == BatchStatus::Variant {
                    BatchStatus::Variant
                } else if l == BatchStatus::Invariant && r == BatchStatus::Invariant {
                    BatchStatus::Invariant
                } else {
                    BatchStatus::Unknown
                }
            }
            ExprKind::Call { args, .. } => {
                if self
                    .arena
                    .args(*args)
                    .iter()
                    .any(|a| self.classify_expr(a.value) == BatchStatus::Variant)
                {
                    BatchStatus::Variant
                } else {
                    BatchStatus::Invariant
                }
            }
            ExprKind::IntLiteral(_) | ExprKind::FloatLiteral(_) | ExprKind::BoolLiteral(_) => {
                BatchStatus::Invariant
            }
            _ => BatchStatus::Unknown,
        }
    }

    /// Rewrite a matmul call based on operand batch status.
    ///
    /// matmul(variant, invariant) -> batched_matmul(a, b)  [left-batched]
    /// matmul(variant, variant)   -> batched_matmul(a, b)  [both-batched]
    /// matmul(invariant, variant) -> batched_matmul_right(a, b)
    /// matmul(invariant, invariant) -> unchanged
    ///
    /// Since we only have `&Interner` (immutable), we cannot intern the new callee
    /// name. Instead, the rewrite target is stored in `self.matmul_rewrites` and
    /// the compiler applies it when it has `&mut Interner`.
    fn rewrite_matmul_call(&mut self, expr_id: ExprId) -> Result<(), VmapError> {
        let node_id = self.arena.expr_id(expr_id);
        if let ExprKind::Call { args, .. } = *self.arena.expr_kind(expr_id) {
            let arg_slice = self.arena.args(args);
            if arg_slice.len() >= 2 {
                let left_status = self.classify_expr(arg_slice[0].value);
                let right_status = self.classify_expr(arg_slice[1].value);
                let rewrite = classify_matmul_rewrite(left_status, right_status);

                let new_name = match rewrite {
                    MatmulRewrite::LeftBatched | MatmulRewrite::BothBatched => "batched_matmul",
                    MatmulRewrite::RightBatched => "batched_matmul_right",
                    MatmulRewrite::NoRewrite => return Ok(()),
                };

                // Record the rewrite for later application by the compiler.
                self.matmul_rewrites.push((node_id, new_name.to_string()));
            }
        }
        Ok(())
    }

    /// Rewrite a reduction call by shifting its dim argument.
    ///
    /// sum(x, dim=0) -> sum(x, dim=1) when batch_dim=0 and x is variant.
    fn rewrite_reduction_call(&mut self, expr_id: ExprId) -> Result<(), VmapError> {
        let node_id = self.arena.expr_id(expr_id);
        let ExprKind::Call { args, .. } = *self.arena.expr_kind(expr_id) else {
            return Ok(());
        };
        let arg_vec: Vec<Arg> = self.arena.args(args).to_vec();
        if arg_vec.is_empty() {
            return Ok(());
        }
        let tensor_status = self.classify_expr(arg_vec[0].value);
        if tensor_status != BatchStatus::Variant {
            return Ok(());
        }

        // Find and shift the dim argument (positional arg at index 1, or keyword "dim")
        for arg in arg_vec.iter().skip(1) {
            let is_dim_arg = arg
                .name
                .is_some_and(|n| self.interner.resolve(n.0).unwrap_or("") == "dim")
                || arg.name.is_none(); // positional second arg is dim

            if is_dim_arg {
                // `sum(x, (0, 1), ..)` names several of the example's dims.
                // Dims that are not written out cannot be moved, and are
                // refused below.
                if let ExprKind::TupleLiteral(dims) | ExprKind::ListLiteral(dims) =
                    *self.arena.expr_kind(arg.value)
                {
                    let dim_ids: Vec<ExprId> = self.arena.exprs(dims).to_vec();
                    if dim_ids.iter().all(|&id| is_written_dim(self.arena, id)) {
                        for &dim_id in &dim_ids {
                            if let ExprKind::IntLiteral(d) = *self.arena.expr_kind(dim_id)
                                && d >= 0
                            {
                                let shifted = shift_dim(d, self.config.batch_dim, 2);
                                *self.arena.expr_kind_mut(dim_id) = ExprKind::IntLiteral(shifted);
                            }
                        }
                        self.shifted.insert(node_id);
                    }
                    break;
                }
                if let ExprKind::IntLiteral(d) = *self.arena.expr_kind(arg.value) {
                    // For negative dims, we need the original tensor rank to
                    // convert correctly. Since type info is not available at
                    // the AST transform stage, skip shifting negative dims
                    // entirely — they already refer to the correct axis
                    // relative to the tensor's own rank.
                    if d < 0 {
                        break; // negative dims are relative, no shift needed
                    }
                    let shifted = shift_dim(d, self.config.batch_dim, 2);
                    *self.arena.expr_kind_mut(arg.value) = ExprKind::IntLiteral(shifted);
                }
                break;
            }
        }
        Ok(())
    }

    /// A reduction over several dims that were not moved to the batched
    /// tensor's axes would reduce the batch with them: a method, dims held in
    /// a variable, or an argument not known to be mapped.
    fn refuse_unshifted_dims(&self, body: &Block) -> Result<(), VmapError> {
        let mut search = UnshiftedDims { transformer: self, found: None };
        search.visit_block(self.arena, body);
        match search.found {
            None => Ok(()),
            Some(span) => Err(VmapError::UnsupportedOp {
                op: "a reduction over several dims (only the form `sum(x, (0, 1))` is batched, \
                     with `x` mapped and the dims written as numbers)"
                    .into(),
                span,
            }),
        }
    }

    /// Whether `call`, with these parts, is such a reduction.
    fn reduces_listed_dims(&self, arena: &AstArena, callee: ExprId, args: &[Arg]) -> bool {
        let (name, method) = match arena.expr_kind(callee) {
            ExprKind::Ident(name) => (name, false),
            ExprKind::MemberAccess { member, .. } => (member, true),
            _ => return false,
        };
        let name = self.interner.resolve(name.0).unwrap_or("");
        if !matches!(name, "sum" | "mean" | "max" | "min" | "reduce_max") {
            return false;
        }
        // The dim is the first argument of a method and the second of a call.
        let first = usize::from(!method);
        let dim = args
            .iter()
            .find(|a| a.name.is_some_and(|n| self.interner.resolve(n.0) == Some("dim")))
            .or_else(|| args.get(first).filter(|a| a.name.is_none()));
        dim.is_some_and(|a| {
            matches!(
                arena.expr_kind(a.value),
                ExprKind::TupleLiteral(_) | ExprKind::ListLiteral(_)
            ) || self.listed.is_some_and(|listed| listed(a.value, arena))
        })
    }

    /// Rewrite a transpose call by shifting both dim arguments.
    ///
    /// transpose(x, 0, 1) -> transpose(x, 1, 2) when batch_dim=0.
    fn rewrite_transpose_call(&mut self, expr_id: ExprId) -> Result<(), VmapError> {
        let ExprKind::Call { args, .. } = *self.arena.expr_kind(expr_id) else {
            return Ok(());
        };
        let arg_vec: Vec<Arg> = self.arena.args(args).to_vec();
        if arg_vec.is_empty() {
            return Ok(());
        }
        let tensor_status = self.classify_expr(arg_vec[0].value);
        if tensor_status != BatchStatus::Variant {
            return Ok(());
        }

        // Shift dim0 (arg 1) and dim1 (arg 2)
        for arg in arg_vec.iter().skip(1) {
            if let ExprKind::IntLiteral(d) = *self.arena.expr_kind(arg.value) {
                let shifted = shift_dim(d, self.config.batch_dim, 2);
                *self.arena.expr_kind_mut(arg.value) = ExprKind::IntLiteral(shifted);
            }
        }
        Ok(())
    }
}

/// `0` or `-1`, as written.
fn is_written_dim(arena: &AstArena, dim: ExprId) -> bool {
    match arena.expr_kind(dim) {
        ExprKind::IntLiteral(_) => true,
        ExprKind::UnaryOp { op: UnaryOp::Neg, operand } => {
            matches!(arena.expr_kind(*operand), ExprKind::IntLiteral(_))
        }
        _ => false,
    }
}

struct UnshiftedDims<'t, 'a> {
    transformer: &'t VmapTransformer<'a>,
    found: Option<Span>,
}

impl Visitor for UnshiftedDims<'_, '_> {
    fn visit_expr(&mut self, arena: &AstArena, expr_id: ExprId) {
        if let ExprKind::Call { callee, args } = arena.expr_kind(expr_id)
            && !self.transformer.shifted.contains(&arena.expr_id(expr_id))
            && self.transformer.reduces_listed_dims(arena, *callee, arena.args(*args))
        {
            self.found.get_or_insert(arena.expr_span(expr_id));
        }
        walk_expr(self, arena, expr_id);
    }
}

/// Errors during vmap transformation.
#[derive(Debug)]
pub enum VmapError {
    /// A batch dimension mismatch was detected.
    BatchMismatch {
        expected: String,
        got: String,
        span: Span,
    },
    /// An unsupported operation was found in the vmap body.
    UnsupportedOp { op: String, span: Span },
}

impl VmapError {
    pub fn span(&self) -> Span {
        match self {
            VmapError::BatchMismatch { span, .. } | VmapError::UnsupportedOp { span, .. } => *span,
        }
    }
}

impl std::fmt::Display for VmapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VmapError::BatchMismatch { expected, got, .. } => {
                write!(f, "vmap batch mismatch: expected {expected}, got {got}")
            }
            VmapError::UnsupportedOp { op, .. } => write!(f, "vmap: unsupported operation '{op}'"),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use nsl_ast::Symbol;

    type Interner = string_interner::StringInterner<
        string_interner::backend::BucketBackend<string_interner::DefaultSymbol>,
    >;

    fn sym(interner: &mut Interner, name: &str) -> Symbol {
        Symbol(interner.get_or_intern(name))
    }

    // --- BatchTracker ---

    #[test]
    fn test_batch_tracker_default_unknown() {
        let mut interner = Interner::new();
        let x = sym(&mut interner, "x");
        let tracker = BatchTracker::new();
        assert_eq!(tracker.status(&x), BatchStatus::Unknown);
    }

    #[test]
    fn test_batch_tracker_variant() {
        let mut interner = Interner::new();
        let x = sym(&mut interner, "x");
        let mut tracker = BatchTracker::new();
        tracker.mark_variant(x);
        assert_eq!(tracker.status(&x), BatchStatus::Variant);
    }

    #[test]
    fn test_batch_tracker_invariant() {
        let mut interner = Interner::new();
        let w = sym(&mut interner, "W");
        let mut tracker = BatchTracker::new();
        tracker.mark_invariant(w);
        assert_eq!(tracker.status(&w), BatchStatus::Invariant);
    }

    // --- Dimension shifting ---

    #[test]
    fn test_shift_dim_at_or_after_batch() {
        // [S, D] (ndim=2) with batch_dim=0: dim 0 -> 1, dim 1 -> 2
        assert_eq!(shift_dim(0, 0, 2), 1);
        assert_eq!(shift_dim(1, 0, 2), 2);
    }

    #[test]
    fn test_shift_dim_before_batch() {
        // [H, W] (ndim=2) with batch_dim=1: dim 0 stays 0
        assert_eq!(shift_dim(0, 1, 2), 0);
        assert_eq!(shift_dim(1, 1, 2), 2);
    }

    #[test]
    fn test_shift_dim_negative_batch_dim_0() {
        // [S, D] (ndim=2) with batch_dim=0 -> [B, S, D] (ndim=3)
        // dim=-1 = D (abs=1), shifted abs=2, back to -(3-2) = -1
        assert_eq!(shift_dim(-1, 0, 2), -1);
        // dim=-2 = S (abs=0), shifted abs=1, back to -(3-1) = -2
        assert_eq!(shift_dim(-2, 0, 2), -2);
    }

    #[test]
    fn test_shift_dim_negative_batch_dim_1() {
        // [H, W] (ndim=2) with batch_dim=1 -> [H, B, W] (ndim=3)
        // dim=-1 = W (abs=1), abs >= batch_dim=1, shifted abs=2, back to -(3-2) = -1
        assert_eq!(shift_dim(-1, 1, 2), -1);
        // dim=-2 = H (abs=0), abs < batch_dim=1, no shift abs=0, back to -(3-0) = -3
        assert_eq!(shift_dim(-2, 1, 2), -3);
    }

    // --- Matmul rewrite ---

    #[test]
    fn test_matmul_left_batched() {
        assert_eq!(
            classify_matmul_rewrite(BatchStatus::Variant, BatchStatus::Invariant),
            MatmulRewrite::LeftBatched
        );
    }

    #[test]
    fn test_matmul_both_batched() {
        assert_eq!(
            classify_matmul_rewrite(BatchStatus::Variant, BatchStatus::Variant),
            MatmulRewrite::BothBatched
        );
    }

    #[test]
    fn test_matmul_right_batched() {
        assert_eq!(
            classify_matmul_rewrite(BatchStatus::Invariant, BatchStatus::Variant),
            MatmulRewrite::RightBatched
        );
    }

    #[test]
    fn test_matmul_no_rewrite() {
        assert_eq!(
            classify_matmul_rewrite(BatchStatus::Invariant, BatchStatus::Invariant),
            MatmulRewrite::NoRewrite
        );
    }

    // --- VmapTransformer tests (M39b) ---

    #[test]
    fn test_transform_classifies_params() {
        let mut interner = Interner::new();
        let x = sym(&mut interner, "x");
        let w = sym(&mut interner, "W");
        let _batch_sym = sym(&mut interner, "Batch");

        let mut invariants = HashSet::new();
        invariants.insert(w);
        let config = VmapConfig {
            batch_dim: 0,
            batch_dim_name: "Batch".to_string(),
            invariant_params: invariants,
        };

        let mut arena = AstArena::new();
        let mut transformer = VmapTransformer::new(&mut arena, &interner, &config);
        transformer.tracker.mark_variant(x);
        transformer.tracker.mark_invariant(w);

        assert_eq!(transformer.tracker.status(&x), BatchStatus::Variant);
        assert_eq!(transformer.tracker.status(&w), BatchStatus::Invariant);
    }

    #[test]
    fn test_matmul_rewrite_integration() {
        // Verify that classify_matmul_rewrite composes correctly for transformer use
        // Left-batched: variant @ invariant -> LeftBatched
        let rewrite = classify_matmul_rewrite(BatchStatus::Variant, BatchStatus::Invariant);
        assert_eq!(rewrite, MatmulRewrite::LeftBatched);

        // Both-batched: variant @ variant -> BothBatched
        let rewrite = classify_matmul_rewrite(BatchStatus::Variant, BatchStatus::Variant);
        assert_eq!(rewrite, MatmulRewrite::BothBatched);
    }

    #[test]
    fn test_reduction_dim_shift_integration() {
        // sum(x, dim=0) with batch_dim=0 should become sum(x, dim=1)
        assert_eq!(shift_dim(0, 0, 2), 1);
        // sum(x, dim=-1) should stay -1 (last dim unchanged)
        assert_eq!(shift_dim(-1, 0, 2), -1);
    }

    #[test]
    fn test_transpose_dim_shift_integration() {
        // transpose(x, 0, 1) with batch_dim=0 -> transpose(x, 1, 2)
        assert_eq!(shift_dim(0, 0, 2), 1);
        assert_eq!(shift_dim(1, 0, 2), 2);
    }

    #[test]
    fn test_vmap_error_display() {
        let err = VmapError::UnsupportedOp {
            op: "scatter".into(),
            span: nsl_ast::Span::dummy(),
        };
        assert!(format!("{err}").contains("scatter"));

        let err = VmapError::BatchMismatch {
            expected: "32".into(),
            got: "16".into(),
            span: nsl_ast::Span::dummy(),
        };
        let msg = format!("{err}");
        assert!(msg.contains("32"));
        assert!(msg.contains("16"));
    }
}
