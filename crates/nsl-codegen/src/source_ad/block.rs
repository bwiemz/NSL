//! What source AD knows about the grad block or train step it extracts, and
//! what it refuses there.
//!
//! The extractor rebuilds a block from its syntax: a name is a value in a
//! graph, and nothing but that graph runs. The tape runs the block itself.
//! Where the graph cannot say what the block says, the block is refused and
//! left to the tape; a value it got wrong would be a wrong gradient with no
//! error. The rules apply once [`WengertExtractor::begin_block`] is called
//! (the compiler's two lowerings); on its own the extractor accepts more.

use std::collections::{HashMap, HashSet};

use nsl_ast::expr::ExprKind;
use nsl_ast::operator::{BinOp, UnaryOp as AstUnaryOp};
use nsl_ast::stmt::StmtKind;
use nsl_ast::{AstArena, ExprId, StmtId, Symbol};
use nsl_semantic::types::Type;

use super::{ArenaCtx, InlineFrame, WengertExtractor};
use crate::compiler::ModuleConst;
use crate::wengert::{PrimalOp, VarId, WengertOp, WengertType};

/// What a variable bound outside the block holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafKind {
    /// A tensor, or a value of unknown type.
    Tensor,
    Float,
    Int,
    IntList,
    Dict,
    /// A `bool` or a number in a register narrower than a word: reading it
    /// refuses the block.
    Narrow(&'static str),
    /// A value no op of the graph takes (a `str`, a tuple, a closure, ...):
    /// reading it refuses the block.
    Opaque(&'static str),
}

impl LeafKind {
    /// What a word-sized variable of type `ty` holds; `None` where the type is
    /// not known.
    pub(crate) fn of_type(ty: &Type) -> Option<LeafKind> {
        use Type as T;
        Some(match unborrowed(ty) {
            T::Unknown | T::Error | T::Void => return None,
            T::Int | T::Int4 | T::Int8 | T::Int16 | T::Int32 | T::Int64 | T::Uint8 => LeafKind::Int,
            T::List(element) if matches!(**element, T::Int | T::Int32 | T::Int64) => LeafKind::IntList,
            T::List(_) => LeafKind::Opaque("a list"),
            T::Dict(..) => LeafKind::Dict,
            T::Tuple(_) => LeafKind::Opaque("a tuple"),
            T::Str => LeafKind::Opaque("a `str`"),
            T::Function { .. } => LeafKind::Opaque("a function"),
            T::Struct { .. } => LeafKind::Opaque("a struct"),
            T::Enum { .. } => LeafKind::Opaque("an enum"),
            T::QuantizedTensor => LeafKind::Opaque("a quantized tensor"),
            T::NoneType => LeafKind::Opaque("`none`"),
            T::Optional(inner) => match LeafKind::of_type(inner) {
                Some(LeafKind::Tensor) => LeafKind::Tensor,
                _ => LeafKind::Opaque("an optional value"),
            },
            T::Bool | T::Float | T::F64 | T::F32 | T::Fp16 | T::Bf16 | T::Fp8E4m3 | T::Fp8E5m2 => {
                LeafKind::Opaque("a number or `bool` held as a word")
            }
            // Including a model: its fields are read by its name, and a
            // function it is passed to is left to the tape by the inliner.
            _ => LeafKind::Tensor,
        })
    }
}

/// What a model or struct field holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldLeaf {
    Tensor,
    Buffer,
    Float,
    /// A pointer-sized value that is not a tensor: an `int`, a list, a `str`.
    Int,
    Opaque(&'static str),
}

struct Outer {
    /// The `Input` leaf the name was registered as.
    leaf: VarId,
    kind: LeafKind,
    /// Whether the block has read the value from outside.
    read: bool,
}

pub(super) struct BlockScope {
    /// The batch of a train step; `None` for a grad block.
    step_param: Option<Symbol>,
    outer: HashMap<Symbol, Outer>,
}

impl WengertExtractor<'_> {
    /// Extract for the compiler's lowering of a grad block (`step_param` is
    /// `None`) or of a train step.
    pub fn begin_block(&mut self, step_param: Option<Symbol>) {
        self.block = Some(BlockScope { step_param, outer: HashMap::new() });
    }

    pub(super) fn is_block(&self) -> bool {
        self.block.is_some()
    }

    /// The module's literal `const`s, which model methods can read.
    pub fn set_module_consts(&mut self, consts: HashMap<Symbol, ModuleConst>) {
        self.module_consts = consts;
    }

    pub fn set_field_leaves(&mut self, fields: HashMap<String, HashMap<String, FieldLeaf>>) {
        self.field_leaves = fields;
    }

    /// Register a variable bound outside the block as an input leaf.
    pub fn register_outer(&mut self, sym: Symbol, rank: Option<usize>, kind: LeafKind) {
        self.register_input_with_rank(sym, rank);
        let leaf = self.symbol_to_var[&sym];
        let ty = match kind {
            LeafKind::Float => Some(WengertType::Scalar),
            LeafKind::Int => Some(WengertType::Integer),
            LeafKind::IntList => Some(WengertType::List),
            LeafKind::Tensor | LeafKind::Dict | LeafKind::Narrow(_) | LeafKind::Opaque(_) => None,
        };
        if let Some(ty) = ty {
            self.list.set_var_type(leaf, ty);
        }
        if let Some(block) = &mut self.block {
            block.outer.insert(sym, Outer { leaf, kind, read: false });
        }
    }

    fn name_of(&self, sym: Symbol) -> String {
        self.interner.resolve(sym.0).unwrap_or("?").to_string()
    }

    /// Leave the block to the tape, saying why. Returns `false`, what a
    /// statement's extraction fails with.
    pub(super) fn refuse(&mut self, why: String) -> bool {
        nsl_log::nsl_log!(WARN, "source-ad",
            "[source-ad] warning: source AD cannot differentiate this block: {why}. \
             This block falls back to tape-based AD."
        );
        self.note_inline_decline(why);
        false
    }

    pub(super) fn refuse_run_time_branch(&mut self) -> bool {
        self.refuse("it branches on a value known only at run time".to_string())
    }

    /// A read of `sym` at `expr`, which resolved to `var`. A value bound
    /// outside the block gets its type here: a `for`, a `match` or a parameter
    /// rebinds a name without codegen recording a type, so what it recorded
    /// may be an earlier binding's. The checker types this use of the name.
    pub(super) fn read_binding(
        &mut self,
        arena: super::ArenaCtx<'_>,
        sym: Symbol,
        var: VarId,
        expr: ExprId,
    ) -> Option<VarId> {
        let checked = self.root_expr_type(arena, expr).and_then(LeafKind::of_type);
        let Some(outer) = self.block.as_mut().and_then(|b| b.outer.get_mut(&sym)) else {
            return Some(var);
        };
        if outer.leaf != var {
            return Some(var);
        }
        outer.read = true;
        let kind = match (outer.kind, checked) {
            // The variable's own register says these.
            (LeafKind::Float | LeafKind::Narrow(_), _) => outer.kind,
            (_, Some(checked)) => checked,
            (LeafKind::Tensor | LeafKind::Dict, None) => outer.kind,
            (_, None) => LeafKind::Opaque("a value of unknown type"),
        };
        let ty = match kind {
            LeafKind::Float => WengertType::Scalar,
            LeafKind::Int => WengertType::Integer,
            LeafKind::IntList => WengertType::List,
            LeafKind::Tensor | LeafKind::Dict => WengertType::Tensor,
            LeafKind::Narrow(what) | LeafKind::Opaque(what) => {
                let name = self.name_of(sym);
                self.refuse(format!("it reads `{name}`, {what}, which source AD does not compute with"));
                return None;
            }
        };
        self.list.set_var_type(var, ty);
        Some(var)
    }

    /// Whether a statement may bind `sym`. Where the name is bound outside
    /// the block the tape performs the rebinding, so the code after the block
    /// (and the next step) sees the new value. The graph writes nothing back.
    pub(super) fn may_bind(&mut self, sym: Symbol, is_let: bool) -> bool {
        // An inlined body has a scope of its own.
        if !self.inline_frames.is_empty() {
            return true;
        }
        let Some(block) = &self.block else {
            return true;
        };
        if block.step_param == Some(sym) {
            return true;
        }
        let Some(outer) = block.outer.get(&sym) else {
            return true;
        };
        let name = self.name_of(sym);
        let why = if block.step_param.is_none() {
            format!("it rebinds `{name}`, which is bound outside the grad block")
        } else if !is_let {
            format!("it assigns to `{name}`, which is bound outside the train step")
        } else if outer.read {
            format!(
                "it reads `{name}` before binding it again, so the value carries from one step \
                 to the next"
            )
        } else if name != "loss" {
            format!("it rebinds `{name}`, which is bound outside the train step")
        } else {
            // The loss must be called `loss`, whatever else is, and the
            // tape has no value to leave behind under that name either: its
            // step frees the loss.
            return true;
        };
        self.refuse(why)
    }

    /// The compound-name prefix `sym` stands for as the object of a field
    /// access or method call: a model instance, found by its name (or the
    /// element a loop over a model array is at). `None` for a name this scope
    /// binds to a value of its own, which is read as a value.
    pub(super) fn model_prefix(&self, sym: Symbol) -> Option<String> {
        if let Some(prefix) = self.symbol_name_overrides.get(&sym) {
            return Some(prefix.clone());
        }
        if let (Some(block), Some(&var)) = (&self.block, self.symbol_to_var.get(&sym))
            && block.outer.get(&sym).is_none_or(|outer| outer.leaf != var)
        {
            return None;
        }
        Some(self.name_of(sym))
    }

    /// A module `const`, read in a model method where no local has its name.
    pub(super) fn module_const(&mut self, sym: Symbol) -> Option<VarId> {
        if !self.is_block() || !matches!(self.inline_frames.last(), Some(InlineFrame::Method { .. })) {
            return None;
        }
        let (value, ty) = match self.module_consts.get(&sym)? {
            ModuleConst::Int(v) => (*v as f64, Some(WengertType::Integer)),
            ModuleConst::Float(v) => (*v, None),
            ModuleConst::Bool(v) => (if *v { 1.0 } else { 0.0 }, None),
            ModuleConst::Str(_) => return None,
        };
        let result = self.alloc_var();
        self.push_op(WengertOp {
            id: self.list.len() as u32,
            result,
            op: PrimalOp::Constant(value),
            inputs: vec![],
            saved_for_backward: false,
            checkpointed: false,
        });
        if let Some(ty) = ty {
            self.list.set_var_type(result, ty);
        }
        Some(result)
    }

    /// The type of the leaf that field `field` of `model` becomes, where it
    /// is not a tensor's. `Err` refuses the block.
    pub(super) fn field_leaf_type(
        &mut self,
        arena: super::ArenaCtx<'_>,
        model: Option<&str>,
        field: &str,
        expr: ExprId,
    ) -> Result<Option<WengertType>, ()> {
        if !self.is_block() {
            return Ok(None);
        }
        let leaf = model.and_then(|m| self.field_leaves.get(m)).and_then(|f| f.get(field));
        match leaf {
            Some(FieldLeaf::Float) => Ok(Some(WengertType::Scalar)),
            Some(FieldLeaf::Int) => Ok(Some(
                match self.root_expr_type(arena, expr) {
                    Some(Type::List(_)) => WengertType::List,
                    _ => WengertType::Integer,
                },
            )),
            Some(&FieldLeaf::Opaque(what)) => {
                self.refuse(format!("it reads the field `.{field}`, {what}"));
                Err(())
            }
            Some(FieldLeaf::Tensor | FieldLeaf::Buffer) | None => Ok(None),
        }
    }

    /// Whether `object.field` may be read out of a dict at run time: `object`
    /// is one, and what it holds under `field` is not known to be a number.
    pub(super) fn may_read_key(
        &mut self,
        arena: super::ArenaCtx<'_>,
        object: ExprId,
        expr: ExprId,
        field: &str,
    ) -> bool {
        let Some(step_param_sym) = self.block.as_ref().map(|b| b.step_param) else {
            return true;
        };
        let step_param =
            matches!(arena.cur.expr_kind(object), ExprKind::Ident(sym) if step_param_sym == Some(*sym));
        let dict = matches!(
            self.root_expr_type(arena, object).map(unborrowed),
            Some(Type::Dict(..))
        );
        if !step_param && !dict {
            return self.refuse(format!("it reads the field `.{field}` of a value that is not a dict"));
        }
        // A number of any width: `dict_get` of an `f32` handed the graph the
        // slot's bits for a tensor.
        let number = self.root_expr_type(arena, expr).map(unborrowed).is_some_and(|ty| {
            crate::types::is_int_type(ty)
                || crate::types::is_float_type(ty)
                || matches!(ty, Type::Str | Type::List(_) | Type::Tuple(_))
        });
        if number {
            return self.refuse(format!("it reads `.{field}`, a dict value that is not a tensor"));
        }
        true
    }

    /// Whether `var` holds a list of ints, which is what `nsl_list_get` reads
    /// a number out of. An element of anything else is not one: a tensor
    /// list's is a tensor, a tuple and a dict are not lists at all.
    pub(super) fn holds_int_list(&self, var: VarId) -> bool {
        match self.list.find_producer(var) {
            Some(op) => match op.op {
                PrimalOp::Passthrough(name)
                    if name == "shape"
                        || name.starts_with(crate::lm_head_inference::CONST_SHAPE_PREFIX) =>
                {
                    true
                }
                PrimalOp::Passthrough(name) if name == "list" => op
                    .inputs
                    .iter()
                    .all(|&v| self.list.var_type(v) == Some(WengertType::Integer)),
                _ => self.list.var_type(var) == Some(WengertType::List),
            },
            None => false,
        }
    }

    /// Whether `x |> right` multiplies by a weight of the model whose method
    /// is being extracted, the one meaning of `|>` the graph has.
    pub(super) fn pipes_into_weight(&self, arena: &AstArena, right: ExprId) -> bool {
        let ExprKind::Ident(sym) = arena.expr_kind(right) else {
            return false;
        };
        !self.symbol_to_var.contains_key(sym)
            && self
                .self_context
                .as_ref()
                .and_then(|context| self.context_to_model_type.get(context))
                .and_then(|model| self.field_leaves.get(model))
                .and_then(|fields| fields.get(&self.name_of(*sym)))
                .is_some_and(|leaf| matches!(leaf, FieldLeaf::Tensor | FieldLeaf::Buffer))
    }

    /// Whether `var` is a literal, or a name bound to one.
    pub(super) fn is_constant(&self, var: VarId) -> bool {
        self.list
            .find_producer(var)
            .is_some_and(|op| matches!(op.op, PrimalOp::Constant(_)))
    }

    /// The value of a condition that is fixed at compile time: literals, the
    /// constants a parameter or local was bound to, and `not`, `and`, `or` and
    /// comparisons of them. Adds nothing to the graph.
    pub(super) fn static_value(&self, arena: &AstArena, expr: ExprId) -> Option<f64> {
        let truth = |holds: bool| Some(if holds { 1.0 } else { 0.0 });
        match arena.expr_kind(expr) {
            ExprKind::IntLiteral(v) => Some(*v as f64),
            ExprKind::FloatLiteral(v) => Some(*v),
            ExprKind::BoolLiteral(v) => truth(*v),
            ExprKind::Paren(inner) => self.static_value(arena, *inner),
            ExprKind::UnaryOp { op: AstUnaryOp::Neg, operand } => Some(-self.static_value(arena, *operand)?),
            ExprKind::UnaryOp { op: AstUnaryOp::Not, operand } => {
                truth(self.static_value(arena, *operand)? == 0.0)
            }
            ExprKind::BinaryOp { left, op, right } => {
                let (l, r) = (self.static_value(arena, *left)?, self.static_value(arena, *right)?);
                match op {
                    BinOp::Eq => truth(l == r),
                    BinOp::NotEq => truth(l != r),
                    BinOp::Lt => truth(l < r),
                    BinOp::Gt => truth(l > r),
                    BinOp::LtEq => truth(l <= r),
                    BinOp::GtEq => truth(l >= r),
                    BinOp::And => truth(l != 0.0 && r != 0.0),
                    BinOp::Or => truth(l != 0.0 || r != 0.0),
                    _ => None,
                }
            }
            ExprKind::Ident(sym) => match self.symbol_to_var.get(sym) {
                Some(&var) => match *self.list.find_producer(var)?.op {
                    PrimalOp::Constant(v) => Some(v),
                    _ => None,
                },
                None if matches!(self.inline_frames.last(), Some(InlineFrame::Method { .. })) => {
                    match self.module_consts.get(sym)? {
                        ModuleConst::Int(v) => Some(*v as f64),
                        ModuleConst::Float(v) => Some(*v),
                        ModuleConst::Bool(v) => truth(*v),
                        ModuleConst::Str(_) => None,
                    }
                }
                None => None,
            },
            _ => None,
        }
    }

    /// A grad block's loss, the value of its last expression; `None` leaves
    /// the block to the tape.
    pub fn extract_block_value(&mut self, arena: &AstArena, stmts: &[StmtId]) -> Option<VarId> {
        let (&last, before) = stmts.split_last()?;
        let StmtKind::Expr(expr) = *arena.stmt_kind(last) else {
            return None;
        };
        let ctx = ArenaCtx::root_only(arena);
        if !self.extract_stmts_ctx(ctx, before) {
            return None;
        }
        let value = self.extract_expr_ctx(ctx, expr).filter(|_| !self.refused_f64);
        let Some(value) = value else {
            self.is_static = false;
            return None;
        };
        if self.list.var_type(value) != Some(WengertType::Tensor) {
            self.refuse("its loss is not a tensor".to_string());
            return None;
        }
        self.validate_block().then_some(value)
    }

    /// The checks of a whole graph. A number stands where the lowering reads
    /// one (`reads_number`), and a literal also where the op took it as the
    /// graph was built and does not look again; where an op takes a tensor
    /// (`takes_tensor`) its bits would be read as a handle. A number that is
    /// not a literal (from outside the block, a field, or computed) is only
    /// ever read: an op that did not read it would have baked something else.
    /// A list of numbers likewise (`may_be_list`). This looks at the
    /// operations, not the source, so a number that reaches one through
    /// parentheses, a `let` or an inlined function's parameter counts.
    pub fn validate_block(&mut self) -> bool {
        let misplaced = self.list.iter().any(|op| {
            op.inputs.iter().enumerate().any(|(i, &var)| match self.list.var_type(var) {
                Some(WengertType::Scalar | WengertType::Integer) => {
                    !reads_number(op.op, i) && (takes_tensor(op.op, i) || !self.is_constant(var))
                }
                Some(WengertType::List) => !may_be_list(op.op, i),
                Some(WengertType::Tensor) | None => false,
            })
        });
        if misplaced {
            return self.refuse("a number is used where an op takes a tensor".to_string());
        }
        if self.tensor_made_number_is_read_raw() {
            return self.refuse(
                "a number computed in the block is used as a shape or an index".to_string(),
            );
        }
        true
    }

    /// Arithmetic on numbers that are not all whole, and a run-time choice
    /// between numbers, are done by tensor ops. A shape or an index takes
    /// the machine word, which would then be that tensor's address.
    fn tensor_made_number_is_read_raw(&self) -> bool {
        use PrimalOp as P;
        let mut made: HashSet<VarId> = HashSet::new();
        for op in self.list.iter() {
            let raw: &[VarId] = match op.op {
                P::Passthrough(name) if name == "list" => op.inputs,
                P::Passthrough(name)
                    if matches!(
                        name.as_str(),
                        "reshape" | "squeeze" | "unsqueeze" | "expand" | "subscript"
                    ) =>
                {
                    op.inputs.get(1..).unwrap_or_default()
                }
                _ => &[],
            };
            if raw.iter().any(|var| made.contains(var)) {
                return true;
            }
            if matches!(op.op, P::Passthrough(_) | P::Input(_) | P::Param(_) | P::Constant(_)) {
                continue;
            }
            // A `Select`'s condition may be a tensor; what it picks decides.
            let operands = match op.op {
                P::Select => op.inputs.get(1..).unwrap_or_default(),
                _ => op.inputs,
            };
            let number = |&var: &VarId| {
                made.contains(&var)
                    || matches!(
                        self.list.var_type(var),
                        Some(WengertType::Scalar | WengertType::Integer)
                    )
            };
            if !operands.is_empty()
                && operands.iter().all(number)
                && self.list.var_type(op.result) == Some(WengertType::Tensor)
            {
                made.insert(op.result);
            }
        }
        false
    }

    /// The leaves whose value is a tensor made outside the graph: each may be
    /// the tensor a grad block differentiates, under another name.
    pub fn tensor_leaves(&self) -> Vec<VarId> {
        self.list
            .iter()
            .filter(|op| match op.op {
                PrimalOp::Input(_) | PrimalOp::Param(_) => true,
                PrimalOp::Passthrough(name) => name.starts_with("dict_get:"),
                _ => false,
            })
            .filter(|op| self.list.var_type(op.result) == Some(WengertType::Tensor))
            .map(|op| op.result)
            .collect()
    }
}

/// Whether the lowering of `op` makes a tensor of a number at input `i`, or
/// reads it as a number.
fn reads_number(op: &PrimalOp, i: usize) -> bool {
    use PrimalOp as P;
    match op {
        P::Relu | P::Sigmoid | P::Tanh | P::Gelu | P::Silu | P::Exp | P::Log | P::Sqrt | P::Abs
        | P::Neg | P::Add | P::Sub | P::Mul | P::Div | P::Select | P::Condition(_) => true,
        // The eps.
        P::RMSNorm { .. } => i == 2,
        P::LayerNorm { .. } => i == 3,
        // The scale.
        P::ScaledDotProductAttention { .. } | P::ScaledDotProductAttentionPacked => i == 3,
        P::Passthrough(name) => match name.as_str() {
            "list" | "arange" => true,
            "full" => i == 1,
            "int" | "float" => i == 0,
            "reshape" | "expand" | "squeeze" | "unsqueeze" | "subscript" => i > 0,
            _ => false,
        },
        _ => false,
    }
}

/// Whether input `i` of `op` is a tensor the lowering passes on as a handle.
fn takes_tensor(op: &PrimalOp, i: usize) -> bool {
    use PrimalOp as P;
    match op {
        P::Matmul | P::Concat { .. } | P::MSELoss | P::L1Loss => true,
        // A clamp's bounds are on the op; only its first input is a tensor.
        P::Clamp { .. } | P::Sum { .. } | P::Mean { .. } | P::Softmax { .. } | P::LogSoftmax { .. }
        | P::Transpose { .. } | P::Embedding | P::LayerNorm { .. } | P::RMSNorm { .. }
        | P::CrossEntropyLoss => i == 0,
        P::Passthrough(name) => {
            i == 0
                && matches!(
                    name.as_str(),
                    "reshape" | "contiguous" | "squeeze" | "unsqueeze" | "expand" | "cos" | "sin"
                        | "rotate_half"
                )
        }
        _ => false,
    }
}

/// Whether input `i` of `op` is read as a list of numbers.
fn may_be_list(op: &PrimalOp, i: usize) -> bool {
    match op {
        PrimalOp::Passthrough(name) => match name.as_str() {
            "list" => true,
            "zeros" | "ones" | "full" | "randn" | "subscript" => i == 0,
            "reshape" | "expand" => i == 1,
            _ => false,
        },
        _ => false,
    }
}

fn unborrowed(ty: &Type) -> &Type {
    match ty {
        Type::Borrow(inner) => unborrowed(inner),
        other => other,
    }
}
