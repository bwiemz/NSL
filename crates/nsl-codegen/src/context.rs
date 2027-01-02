use cranelift_codegen::ir::{self, types as cl_types};
use cranelift_frontend::Variable;
use nsl_ast::Symbol;
use std::collections::{HashMap, HashSet};

use crate::ownership_expr::Ownership;

/// Per-function loop tracking for break/continue.
pub struct LoopContext {
    /// Block to jump to on `continue`. For while loops this is the header (condition check).
    /// For for-loops this is the increment block (so counter gets incremented before rechecking).
    pub continue_block: ir::Block,
    pub exit_block: ir::Block,
    /// Active DataLoader batch dict for this loop, when applicable.
    pub batch_var: Option<Variable>,
}

/// Struct field layout info.
#[derive(Clone)]
pub struct StructField {
    pub name: String,
    pub cl_type: cl_types::Type,
    pub offset: usize,
    /// What the field holds, from its declared type.
    pub kind: FieldKind,
    /// Whether the slot can be null: no initializer, `none`, or `Optional`.
    pub may_be_unset: bool,
}

/// What a model (or struct) field holds, decided from its DECLARED type when
/// the layout is collected (`compiler/collection.rs`). `cl_type` cannot say:
/// a tensor, a `Buffer`, a sub-model, a `str` and an `int` are all `I64`
/// slots. Every walk over a model's tensors used to take `I64` to mean
/// "tensor", so an `int` field's value reached the runtime as a tensor handle
/// ("invalid tensor handle 0x3"), and a `Buffer` trained like a parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldKind {
    /// `Tensor`, `Param<...>`, or a declaration that does not
    /// pin the kind down (`_`, a union with a tensor member): a parameter. It
    /// trains unless `_`-prefixed, `inv_freq`, or `@freeze`-frozen.
    Tensor,
    /// `Buffer<...>` (spec/02): non-trainable tensor state. `model_save` and
    /// `model_load` carry it like a `_`-prefixed tensor; it is never in the
    /// optimizer's parameter list, so neither AD mode trains it.
    Buffer,
    /// A sub-model, a struct or a `[Model; N]` array: the walks descend into
    /// it through `model_field_types`.
    Nested,
    /// Not a tensor: `int`, `float`, `bool`, `str`, a list, a tuple, ...
    Scalar,
}

/// Struct memory layout.
#[derive(Clone)]
pub struct StructLayout {
    pub name: String,
    pub fields: Vec<StructField>,
    pub total_size: usize,
    /// B.2.1: byte offset of the single adapter-sidetable pointer slot.
    /// `None` when no `@adapter` decorator is active in this compile. When
    /// `Some(o)`, the slot at byte offset `o` holds an `i64` pointer to a
    /// heap-allocated table of adapter-tensor pointers, indexed by the linear
    /// position of each synthesized field across all active adapter sites
    /// targeting this model. Field access for synthesized names (`lora_A_*`,
    /// `lora_B_*`, `ia3_scale_*`, `gate_*`) routes through this slot.
    pub adapter_sidetable_offset: Option<usize>,
}

/// Tensor temporary tracking and cleanup state.
/// Manages intermediate tensor results that need freeing after statements,
/// DataLoader pointers, and scoped cleanup for loops.
pub struct TensorCleanupState {
    /// Cranelift Values of intermediate tensor results that need freeing after the current statement.
    /// Prevents memory leaks from compound expressions like `a + b + c`.
    pub tensor_temporaries: Vec<ir::Value>,
    /// The lists made for the loops being compiled, which a `return` out of
    /// them frees; see [`crate::iteration`].
    pub loop_containers: Vec<(ir::Value, bool)>,
    /// Cranelift Values of DataLoader pointers that need stop+free at scope exit.
    pub dataloader_vars: Vec<ir::Value>,
    /// The handles in `dataloader_vars` made by `TensorLoader`, whose batches
    /// are `{x, y}` rather than `{input_ids, labels}`.
    pub row_loader_vars: std::collections::HashSet<ir::Value>,
    /// Stack of scope markers into tensor_temporaries, pushed on loop entry, popped on exit.
    /// Used to emit cleanup at break/continue without corrupting compiler state.
    pub temp_scope_stack: Vec<usize>,
    /// Temporaries below this index are still in use by an enclosing
    /// statement (a `match` subject, while its arms run): a statement's end
    /// does not free them.
    pub temp_floor: usize,
    /// What a `match` arm's name is bound to when the subject is one of the
    /// temporaries above: the same tensor under a value of its own, so that
    /// nothing takes the name for this statement's to give away.
    pub match_aliases: std::collections::HashSet<ir::Value>,
    /// Non-loop batch dict variables that must be freed on explicit return.
    pub active_batch_vars: Vec<Variable>,
    /// True when inside a DataLoader for-loop with runtime scope tracking.
    /// Suppresses codegen-level tensor_temporaries cleanup to avoid double-free
    /// with scope_end (which handles all cleanup at end of each iteration).
    pub in_scoped_loop: bool,

    /// ELTLS (spec §4.2): per-Value ownership state. Populated by producer
    /// sites in compile_*. Missing entries are treated as Ownership::Unknown
    /// (strict fallback).
    pub expr_ownership: HashMap<ir::Value, Ownership>,

    /// ELTLS: deterministic list of Values currently in the Owned state.
    /// Iterated at statement boundaries in insertion order for stable,
    /// test-friendly cleanup.
    ///
    /// Invariant: for every v in owned_temporaries,
    ///   expr_ownership[v] == Ownership::Owned.
    /// Consumption by a linear-last-use FFI removes from this Vec.
    pub owned_temporaries: Vec<ir::Value>,

    /// ELTLS: per-function counter of consumer sites that hit Unknown.
    /// Goal: zero for hot-path functions after full rollout.
    pub unknown_ownership_count: usize,

    /// ELTLS v2a (spec §6.2): Values born from a table-classified
    /// OwnedNewResult FFI during the CURRENT statement, registered at the
    /// dispatch boundary (`register_dispatch_result_ownership`). The
    /// nested-expression tracker accepts membership here as proof the
    /// value is an anonymous fresh temporary of this statement — WITHOUT
    /// a per-name allowlist entry. Cleared at every `compile_stmt` entry:
    /// the per-statement lifetime is what makes the check sound. A value
    /// bound to a variable in an earlier statement can be the SAME
    /// Cranelift Value a later identity-shaped dispatch returns (SSA
    /// use_var in one block), and tracking it there would free the live
    /// binding — clearing per statement makes that shape unmatchable.
    pub dispatch_fresh: std::collections::HashSet<ir::Value>,
}

impl TensorCleanupState {
    pub fn new() -> Self {
        TensorCleanupState {
            tensor_temporaries: Vec::new(),
            loop_containers: Vec::new(),
            dataloader_vars: Vec::new(),
            row_loader_vars: std::collections::HashSet::new(),
            temp_scope_stack: Vec::new(),
            temp_floor: 0,
            match_aliases: std::collections::HashSet::new(),
            active_batch_vars: Vec::new(),
            in_scoped_loop: false,
            expr_ownership: HashMap::new(),
            owned_temporaries: Vec::new(),
            unknown_ownership_count: 0,
            dispatch_fresh: std::collections::HashSet::new(),
        }
    }
}

impl Default for TensorCleanupState {
    fn default() -> Self {
        Self::new()
    }
}

/// Ownership and linear-type lowering state.
/// Tracks linear tensor consumption.
pub struct OwnershipState {
    /// M38b: Ownership lowering state for linear types free-at-consumption.
    /// `Some` when `--linear-types` is active and the function has ownership metadata.
    pub lowering: Option<crate::ownership::OwnershipLowering>,
    /// M38b: Cranelift Values of linear tensors consumed in the current statement.
    /// After statement-level cleanup, these are freed via `nsl_tensor_free` instead
    /// of waiting for scope exit. Only populated when `lowering.is_some()`.
    pub linear_consume_pending: Vec<ir::Value>,
}

impl OwnershipState {
    pub fn new() -> Self {
        OwnershipState {
            lowering: None,
            linear_consume_pending: Vec::new(),
        }
    }
}

impl Default for OwnershipState {
    fn default() -> Self {
        Self::new()
    }
}

/// Boolean flags that control codegen behavior for the current function.
/// Groups all simple on/off switches that modify compilation strategy.
pub struct CodegenFlags {
    /// True when compiling a @no_grad function body — emit tape_resume before returns.
    pub is_no_grad: bool,
    /// True when compiling a custom datatype method body (pack/unpack).
    /// Disables the "both indeterminate types → tensor" heuristic for binary ops.
    pub in_dtype_method: bool,
    /// True when compiling an element-wise unpack method body.
    /// Return statements should bitcast f64→i64 before returning.
    pub dtype_unpack_ret_bitcast: bool,
    /// True when compiling an expression via the unfused (training) path inside try_auto_fuse.
    /// Prevents infinite recursion when compile_expr re-enters try_auto_fuse.
    pub in_fuse_bypass: bool,
    /// True when compiling a train block step body (inside tape recording).
    /// Suppresses freeing tensor temporaries since backward needs them alive.
    pub in_tape_region: bool,
    /// True while compiling a `grad`, `train` or `distill` block, whose tape
    /// records some tensors by address.
    pub in_ad_block: bool,
    /// Nesting depth inside branch-only control flow bodies such as if/elif/else and match arms.
    pub conditional_depth: usize,
    /// True while compiling code that executes once per yielded DataLoader batch inside train blocks.
    pub in_dataloader_batch_scope: bool,
    /// M35: True when compiling a function with @fp8_compute decorator.
    /// MatMul ops use nsl_fp8_matmul_training for E5M2 backward tape recording.
    pub is_fp8_compute: bool,
    /// True while compiling an expression that may evaluate to a data loader
    /// handle: a `for` iterable, the argument of `len`, or a binding.
    pub loader_handle_ok: bool,
}

impl CodegenFlags {
    pub fn new() -> Self {
        CodegenFlags {
            is_no_grad: false,
            in_dtype_method: false,
            dtype_unpack_ret_bitcast: false,
            in_fuse_bypass: false,
            in_tape_region: false,
            in_ad_block: false,
            conditional_depth: 0,
            in_dataloader_batch_scope: false,
            is_fp8_compute: false,
            loader_handle_ok: false,
        }
    }
}

impl Default for CodegenFlags {
    fn default() -> Self {
        Self::new()
    }
}

/// Controls how `self` and `self.<field>` are lowered inside model methods.
#[derive(Debug, Clone)]
#[derive(Default)]
pub enum SelfResolution {
    /// Normal model method: `self` is bound to block_params[0] (struct pointer)
    /// and field accesses go through `struct_layouts`. Existing behavior.
    #[default]
    StructPointer,
    /// @export model method: `self` is phantom. `self.<field>` lowers to
    /// `load(weight_ptrs + field_index*8)` where `weight_ptrs_var` holds the
    /// Cranelift variable carrying the leading arg.
    WeightPtrsArray {
        weight_ptrs_var: cranelift_frontend::Variable,
    },
}


/// How a name held what it had no reference to, where paths split; see
/// [`crate::compiler::Compiler::begin_paths`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct Lent {
    /// It was a borrow.
    pub(crate) borrowed: bool,
    /// Its type was not a tensor's, so nothing released it.
    pub(crate) untyped: bool,
}

/// Per-function compilation state (variables, loops).
pub struct FuncState {
    pub variables: HashMap<Symbol, (Variable, cl_types::Type)>,
    /// The `let` statement that last bound each name in this function: a
    /// binding-scoped `@freeze` applies to a train block's model only when
    /// that model's variable was bound by the decorated statement.
    pub binding_stmts: HashMap<Symbol, nsl_ast::NodeId>,
    /// Scope-aware liveness for FUNCTION-VALUED local bindings (nested
    /// `fn`s, lambda / fn-typed `let`s, params). `variables` is
    /// function-flat by Cranelift-frontend design and NEVER unbinds, but
    /// the CHECKER is block-scoped — a nested `fn sum` declared inside
    /// an if-arm is out of scope after the arm, and a later `sum(t)`
    /// resolves to the BUILTIN. The shadow-dispatch guard in
    /// `compile_call` must therefore consult THIS map, not `variables`:
    /// trusting the flat map rerouted post-scope builtin/module-fn
    /// calls into a dead (undefined-on-path or stale) function pointer
    /// — a runtime crash, review HIGH on 371ee02f. Keyed by symbol with
    /// a liveness count so shadowing across nested scopes balances.
    pub live_fn_bindings: HashMap<Symbol, u32>,
    /// One entry per OPEN binding scope (if/elif/else arms, loop bodies,
    /// match arms, block expressions), listing the symbols registered in
    /// that scope. `pop_fn_binding_scope` decrements their liveness.
    /// Registration with NO open scope is a function-root binding
    /// (params, top-level nested fns) and stays live for the whole
    /// function — which is exactly the checker's scoping for those.
    pub fn_binding_scopes: Vec<Vec<Symbol>>,
    pub param_symbols: HashSet<Symbol>,
    /// The names that hold a number or a flag at every binding of this body
    /// (see [`crate::compiler::Compiler::number_names`]).
    pub(crate) number_names: HashSet<Symbol>,
    pub non_owning_symbols: HashSet<Symbol>,
    /// The `if` expressions of unknown type with an arm that borrows: what
    /// they yield is nobody's to release (see `compile_if_expr`).
    pub(crate) borrowed_ifs: HashSet<nsl_ast::NodeId>,
    /// Names that take a reference to what they borrow, see
    /// [`crate::branch_bindings`].
    pub(crate) owning_names: HashMap<Symbol, bool>,
    /// The names of a function body of which no use leaves a holder behind
    /// ([`crate::rebound_params`]).
    pub(crate) plain_release: HashSet<Symbol>,
    /// Names whose borrow mark may not fit the path taken: the marks are kept
    /// in the order statements are compiled, not the order they run. See
    /// [`crate::branch_bindings`].
    pub(crate) flagged_names: HashSet<Symbol>,
    /// For each slot of a flagged name, a byte that is 1 at run time while it
    /// holds a borrow.
    pub(crate) borrow_flags: HashMap<u32, Variable>,
    /// The function is declared `-> Tensor`.
    pub(crate) returns_tensor: bool,
    /// And what it can then hand back without holding, see
    /// [`crate::lent_results`].
    pub(crate) return_sources: Option<std::rc::Rc<crate::lent_results::ReturnSources>>,
    /// The references this function holds to tuples.
    pub(crate) tuples: crate::tuple_ownership::TupleState,
    /// Names a pattern bound (destructuring, `for`, `while let`, `match`).
    /// What they hold may belong to what it came from, so `return |x| ...`
    /// does not release them.
    pub pattern_bound_symbols: HashSet<Symbol>,
    /// Names that so far only a loop has bound. The program cannot read such
    /// a name after its loop, so a later loop has no value to keep for it.
    pub(crate) loop_only_names: HashSet<Symbol>,
    /// For each statement being compiled whose parts may not all run, the
    /// names that held no reference of their own where it began.
    pub(crate) lent_paths: Vec<HashMap<Symbol, Lent>>,
    pub dataloader_symbols: HashSet<Symbol>,
    pub borrowed_batch_symbols: HashSet<Symbol>,
    pub loop_stack: Vec<LoopContext>,
    /// The handles of the train blocks being lowered that follow their model's
    /// fields (`stmt_train::param_sync`), which a `return` has to release.
    pub(crate) param_syncs: Vec<ir::Value>,
    pub current_block: Option<ir::Block>,
    /// Tensor temporary and cleanup tracking.
    pub cleanup: TensorCleanupState,
    /// Ownership and linear-type lowering state.
    pub ownership: OwnershipState,
    /// Boolean flags controlling codegen behavior.
    pub flags: CodegenFlags,
    /// Tracks resolved symbolic dimensions for M28 dynamic shapes assertions.
    pub symbolic_dims: crate::dynamic_shapes::SymbolicDimTracker,
    /// FBIP Phase 2: Per-binding use counts for single-use optimization.
    /// When a binding is referenced exactly once, the codegen can emit in-place
    /// op variants and skip clones.
    pub use_counts: Option<crate::use_count::UseCountMap>,
    /// M36: Cranelift Variable holding the GPU slab base pointer (from nsl_gpu_slab_init).
    /// When Some, slab-planned tensors use offsets into this slab instead of alloc_managed.
    pub slab_ptr_var: Option<Variable>,
    /// M52b: Maps Cranelift Value → weight name in WeightMap.
    /// Set when compile_member_access loads a model weight field that exists in the WeightMap.
    pub weight_values: HashMap<cranelift_codegen::ir::Value, String>,
    /// CSHA A.2.1a: Forward inverse of `weight_values` — weight name → most-recent
    /// Cranelift Value that loaded it. The FA call site uses this to resolve
    /// bridge `FusionMark.param_name` strings (e.g. `"TransformerBlock.wq"`) to
    /// the already-loaded weight pointer without re-emitting the load.
    ///
    /// If the same weight is loaded more than once in a function, the last load
    /// wins — this is safe because weight tensors are immutable and both Values
    /// point to the same runtime tensor.
    pub weights_by_name: HashMap<String, cranelift_codegen::ir::Value>,
    /// M44: Name of the function currently being compiled.
    /// Used by generate() to look up @grammar decorator configs.
    pub current_function_name: Option<String>,
    /// Semantic types for variables, used by step-variable cleanup to identify tensors.
    pub variable_types: HashMap<Symbol, nsl_semantic::types::Type>,
    /// Parameters that take a reference of their own, and the other names for
    /// them; see `rebound_params.rs`.
    pub rebound_params: HashSet<Symbol>,
    /// ELTLS Task 16.1: Symbols that were pre-declared by the loop-body
    /// let-tensor predeclare pass. Used by eltls_clear_old_slot to unlock
    /// the slot-free path even when variable_types has no recorded entry
    /// (e.g., the first iteration of the loop before the let statement
    /// has been compiled). The slot is initialized to zero by the
    /// predeclare pass, and nsl_tensor_free_if_valid tolerates the null
    /// pointer on the first iteration.
    pub eltls_loop_predeclared: HashSet<Symbol>,
    /// Dict-local tensor lifetime: `Dict<_, Tensor>` locals that
    /// `dict_lifetime::collect_sweepable_dict_locals` proved safe to free
    /// with `nsl_dict_free_tensor_values` in the return-local sweep
    /// (single top-level call binding, subscript reads only, never
    /// returned/passed/stored-into). Empty when the body was never
    /// scanned — the sweep then adds nothing, which is the pre-existing
    /// leak-not-crash behavior.
    pub sweepable_dict_locals: HashSet<Symbol>,
    /// The loop-rebind subset of the dict sweep plan: dict locals bound in
    /// the DIRECT body of a top-level loop, used only inside it. The loop
    /// lowering zero-predeclares their slot; `compile_var_decl` frees the
    /// previous iteration's dict before each rebind; the return sweep
    /// (they are also in `sweepable_dict_locals`) frees the last one.
    pub dict_loop_rebind: HashSet<Symbol>,
    /// The syms from `dict_loop_rebind` whose slot the loop lowering
    /// ACTUALLY zero-predeclared. The rebind clear keys off THIS set, not
    /// `dict_loop_rebind`: a loop-body decl can shadow a function
    /// PARAMETER (checker-legal — the body is a child scope), which the
    /// scan cannot see; the predeclare skips such syms because the slot
    /// already exists, and a clear keyed on the plan alone would hand the
    /// caller's tensor to `nsl_dict_free_tensor_values` — memory
    /// corruption, review HIGH-1 on d114b5d7, reproduced. Keying on the
    /// inserted set inherits the predeclare's exact skip conditions.
    pub dict_loop_predeclared: HashSet<Symbol>,
    /// M62 Task 4: controls how `self` and `self.<field>` are lowered
    /// inside model methods. Default is `StructPointer` (existing behavior).
    /// Set to `WeightPtrsArray` by the @export method compiler (Task 6).
    pub self_resolution: SelfResolution,
    /// Strings, lists, dicts, structs and closures that names here own.
    pub(crate) owned: crate::owned_locals::OwnedSlots,
    /// The references the statements being compiled have taken to what they
    /// read, see [`crate::holds`].
    pub(crate) holds: crate::holds::Holds,
    /// The dict read an operator asks to be lent the stored tensor, not a
    /// copy of it; see `compile_operand`. Only the read of this node takes it.
    pub(crate) lend_read: Option<nsl_ast::NodeId>,
    /// True when compiling `main()` (top-level script body).
    pub in_main: bool,
    /// Depth of enclosing `catch { ... }` expressions.
    pub catch_depth: u32,
}

impl Default for FuncState {
    fn default() -> Self {
        Self::new()
    }
}

impl FuncState {
    pub fn new() -> Self {
        FuncState {
            variables: HashMap::new(),
            binding_stmts: HashMap::new(),
            live_fn_bindings: HashMap::new(),
            fn_binding_scopes: Vec::new(),
            param_symbols: HashSet::new(),
            number_names: HashSet::new(),
            non_owning_symbols: HashSet::new(),
            borrowed_ifs: HashSet::new(),
            owning_names: HashMap::new(),
            plain_release: HashSet::new(),
            flagged_names: HashSet::new(),
            borrow_flags: HashMap::new(),
            returns_tensor: false,
            return_sources: None,
            tuples: Default::default(),
            pattern_bound_symbols: HashSet::new(),
            loop_only_names: HashSet::new(),
            lent_paths: Vec::new(),
            dataloader_symbols: HashSet::new(),
            borrowed_batch_symbols: HashSet::new(),
            loop_stack: Vec::new(),
            param_syncs: Vec::new(),
            current_block: None,
            cleanup: TensorCleanupState::new(),
            ownership: OwnershipState::new(),
            flags: CodegenFlags::new(),
            symbolic_dims: crate::dynamic_shapes::SymbolicDimTracker::new(),
            use_counts: None,
            slab_ptr_var: None,
            weight_values: HashMap::new(),
            weights_by_name: HashMap::new(),
            current_function_name: None,
            variable_types: HashMap::new(),
            rebound_params: HashSet::new(),
            eltls_loop_predeclared: HashSet::new(),
            sweepable_dict_locals: HashSet::new(),
            dict_loop_rebind: HashSet::new(),
            dict_loop_predeclared: HashSet::new(),
            self_resolution: SelfResolution::StructPointer,
            owned: Default::default(),
            holds: Default::default(),
            lend_read: None,
            in_main: false,
            catch_depth: 0,
        }
    }

    /// Open a binding scope for `live_fn_bindings`. Call at the start of
    /// every lowering that compiles a checker-scoped statement list
    /// (if/elif/else arms, loop bodies, match arms, block expressions);
    /// pair with `pop_fn_binding_scope` at its end.
    pub fn push_fn_binding_scope(&mut self) {
        self.fn_binding_scopes.push(Vec::new());
    }

    /// Close the innermost binding scope, retiring the fn-value bindings
    /// it registered. Direction of failure, stated carefully (the first
    /// draft of this comment had it BACKWARDS — review LOW on 682641ca):
    /// a missed POP *widens* liveness, and because the flat `variables`
    /// entry also persists, widened liveness is exactly the STALE-REROUTE
    /// direction — the dangerous one. An EXTRA pop is the safe direction
    /// (under-liveness falls back to builtin precedence, the pre-guard
    /// behavior). Today every skipped-pop path is an `Err` propagation
    /// that aborts the whole function compile, so no live window exists;
    /// any future error-recovery path must keep the pairs balanced.
    pub fn pop_fn_binding_scope(&mut self) {
        if let Some(scope) = self.fn_binding_scopes.pop() {
            for sym in scope {
                if let Some(n) = self.live_fn_bindings.get_mut(&sym) {
                    *n -= 1;
                    if *n == 0 {
                        self.live_fn_bindings.remove(&sym);
                    }
                }
            }
        }
    }

    /// Record a function-valued binding (nested `fn`, lambda / fn-typed
    /// `let`, fn-typed param) as live in the innermost open scope — or
    /// for the whole function when no scope is open (params, top-level
    /// nested fns), matching the checker's scoping.
    pub fn register_fn_binding(&mut self, sym: Symbol) {
        *self.live_fn_bindings.entry(sym).or_insert(0) += 1;
        if let Some(top) = self.fn_binding_scopes.last_mut() {
            top.push(sym);
        }
    }
}
