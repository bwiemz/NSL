//! Parameter escape analysis (roadmap item 1: "alias + escape analysis").
//!
//! # The problem this solves
//!
//! Both user-function calls (`expr/calls.rs`) and model-method calls
//! (`expr/advanced.rs`) compile their arguments with `compile_expr`, NOT
//! `compile_nested_expr`, so an argument that is itself a fresh allocation is
//! never registered as a statement temporary and is never freed. The refusal
//! is deliberate and is documented at both sites:
//!
//! > the callee may ESCAPE a param (member-assign stores the raw pointer with
//! > no retain — `fn set(self, t): self.buf = t`), so freeing a tracked owning
//! > arg at statement end is a use-after-free on the stored field. Owning
//! > call-result args strand instead (status quo).
//!
//! That blanket refusal costs real memory. In `TransformerBlock.forward`
//!
//! ```text
//! let h = x + self.attn.forward(self.attn_norm.forward(x), training)
//! return h + self.ffn.forward(self.ffn_norm.forward(h), training)
//! ```
//!
//! every norm output is a fresh tensor handed straight to a method that only
//! reads it — and every one of them stranded. Measured at Coder-50M `[2,1024]`
//! on an RTX 5070 Ti: ~0.65 GB per forward, with all 17 RMSNorm outputs of a
//! forward still resident.
//!
//! This module replaces the blanket refusal with a decision: a fresh argument
//! may be released at statement end **iff the callee's matching parameter is
//! proven not to escape**.
//!
//! # What "escapes" means here
//!
//! Parameter `p` escapes if the handle passed in can still be reachable after
//! the call returns. In NSL every such store is syntactically visible in the
//! callee body, because a callee body is NSL source:
//!
//!   * it is returned (`return p`, or returned through an alias of `p`),
//!   * it is stored into a field or a container element (`self.buf = p`,
//!     `xs[i] = p`),
//!   * it is placed in an aggregate literal (`[p]`, `(p, q)`, `{"k": p}`),
//!     unless that is the list `stack` or `tensor_cat` copies from,
//!   * it is captured by a lambda, or named by the element or an iterable of
//!     a comprehension other than to index or filter. A `range` there whose
//!     bounds only read their names may count for nothing: see below,
//!   * it is yielded,
//!   * it is passed to a callee that escapes it in turn.
//!
//! Anything else — arithmetic, matmul, activations, reductions, norms — is a
//! read that produces a fresh result.
//!
//! # Aliasing
//!
//! Escape is tracked over *aliases*, not just the bare symbol, so
//! `let v = p.reshape([...]); return v` correctly escapes `p`. A value aliases
//! `p` when it is `p`, a local previously assigned from an alias of `p`, or the
//! result of an alias-preserving operation on one (`ALIAS_PRESERVING_METHODS`,
//! subscripting, parenthesisation, branch joins). Fresh-result operations
//! (binary/unary ops, non-aliasing method calls, plain calls) break the chain.
//!
//! # Soundness posture
//!
//! Every expression a body evaluates is walked, an assignment target's and a
//! callee's included: a call anywhere in one may keep its argument.
//!
//! Every axis defaults to "escapes":
//!
//!   * an unknown callee (function pointer, indirect call, a name two
//!     imported modules declare) escapes every argument,
//!   * a callee we have no body for escapes every argument, except the
//!     builtins [`builtin_effect`] lists as keeping none,
//!   * the expression walker is an EXHAUSTIVE match over `ExprKind` with no
//!     catch-all, so a new variant is a compile error rather than a silently
//!     missed escape,
//!   * an unmodelled STATEMENT form (`train`/`grad`/`distill`/`quant`/`serve`
//!     bodies, which are compiled against the ENCLOSING state and therefore do
//!     see enclosing parameters) escapes every parameter,
//!   * a call to a name in `RETAINING_BUILTINS` escapes its arguments,
//!   * variadic and arity-mismatched calls escape.
//!
//! Two fixpoints, both monotone:
//!
//!   * ACROSS functions, `param_escapes` starts optimistic (nothing escapes)
//!     and only ever gains escapes, and is consulted only after it settles.
//!   * WITHIN a body, `aliases` uses WEAK updates (a symbol accumulates every
//!     taint it is ever bound to) and the body is re-walked until neither
//!     `aliases` nor `escaped` grows. Weak updates are what make branch joins
//!     and loop-carried aliases correct: a strong update let the
//!     last-walked `if`/`else` arm clobber the other, and let a re-walk of
//!     `let cur = zeros(...)` wipe what the previous pass had learned.
//!
//! Every one of those five bullets and both fixpoint properties exists because
//! an adversarial review found a concrete use-after-free without it; see the
//! regression tests at the bottom of this file, each named for its path.
//!
//! Imported functions and model methods are read from their modules' own
//! source; see [`Modules`].
//!
//! Set `NSL_NO_ESCAPE_ANALYSIS=1` to force the old blanket-refusal behaviour.
//!
//! # Two verdicts
//!
//! Releasing a tensor a statement made asks one question, and releasing what a
//! list slot holds another. The first is answered as it always has been
//! ([`EscapeAnalysis::param_is_captive`]). The second is answered by stricter
//! rules ([`EscapeAnalysis::param_only_reads`]), which also count a result
//! that can be the argument itself (`p.to(f32)`, `p.T`) and walk every part of
//! a body. Those rules find more arguments kept, which for a slot only means
//! that a tensor is not released, as before. Applied alone to temporaries
//! they leaked ones the compiler had always freed, so a tensor temporary is
//! released where either verdict allows it
//! ([`EscapeAnalysis::temporary_is_captive`]).
//!
//! What the sections above say of targets, callees, comprehensions and
//! `stack` lists holds of the stricter rules only.
//!
//! A `range` that only reads its bounds keeps nothing, and the stricter rules
//! judge it so. The first rules may not take that alone: they skip conditions,
//! indices, targets and callees, and a name in a bound can be all that keeps
//! what a skipped part stores, here or in a caller. So they release a
//! parameter for it only where the stricter rules release it too
//! ([`EscapeAnalysis::release_range_bounds`]). Where some body declares a
//! function under a builtin's name, neither set takes a bound that way.
//!
//! # Across modules
//!
//! An imported body is read without its types, so a call in it on a field
//! (`self.attn.forward_cached(..)`) is resolved by name or not at all. The
//! module that compiles the body has the types, and exports what it proved
//! there by a third set of rules: the stricter ones, following a call only
//! where it names its callee exactly ([`Proofs`]). A later compile takes those
//! verdicts as they stand, for calls it can name as exactly.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use nsl_ast::decl::FnDef;
use nsl_ast::expr::{Expr, ExprKind, SubscriptKind};
use nsl_ast::pattern::Pattern;
use nsl_ast::stmt::{Block, Stmt, StmtKind};
use nsl_ast::visitor::{walk_block, walk_expr, walk_stmt, Visitor};
use nsl_ast::Symbol;

/// Tensor methods whose result may alias the receiver's storage. A value
/// derived through one of these keeps the receiver's escape taint.
///
/// `clone`/`contiguous` are here conservatively: each can hand back the
/// receiver's own handle. `to` is not: it can too, but every result of it is a
/// counted reference (`nsl_tensor_to_{dtype,custom_dtype,device}`), so what
/// is derived from it stays alive when the argument is released. Listing it
/// stranded the temporary passed to `fn f(t): return t.to(f64)`.
const ALIAS_PRESERVING_METHODS: &[&str] = &[
    "reshape",
    "view",
    "view_as",
    "transpose",
    "permute",
    "squeeze",
    "unsqueeze",
    "expand",
    "expand_as",
    "broadcast_to",
    "flatten",
    "slice",
    "narrow",
    "select",
    "index_select",
    "chunk",
    "split",
    "t",
    "detach",
    "contiguous",
    "clone",
    "as_type",
    "astype",
];

/// Free functions and methods that STORE a tensor argument somewhere outliving
/// the call. Anything named here escapes every argument.
///
/// Kept deliberately broad — a false entry costs one stranded tensor, a
/// missing entry costs a use-after-free.
const RETAINING_BUILTINS: &[&str] = &[
    "append",
    "push",
    "insert",
    "extend",
    "add",
    "put",
    "set",
    "store",
    "save",
    "list_push",
    "dict_set",
    "dict_insert",
    "model_save",
    "model_load",
    "checkpoint_save",
    "dataloader",
    "DataLoader",
    "TensorLoader",
    "register_buffer",
    "register_parameter",
    "cache_put",
    "kv_cache_store",
    "tape_record",
];

/// Per-function escape result: one flag per DECLARED parameter, in source
/// order. For a model method that includes the leading `self`, which the
/// parser materialises as an ordinary `Param` named `"self"` — see
/// `arg_offset`.
#[derive(Debug, Clone, Default)]
pub struct EscapeInfo {
    pub param_escapes: Vec<bool>,
    /// 1 when the first declared parameter is `self`, else 0. Call sites pass
    /// ARGUMENT indices, which exclude the receiver, so the public query adds
    /// this to line the two up. Getting this wrong silently consults the
    /// neighbouring parameter's flag.
    pub arg_offset: usize,
    /// True when any declared parameter is variadic. Such a callee has no
    /// 1:1 argument-to-parameter mapping, so no argument is ever captive.
    pub variadic: bool,
    /// Parameters passed, directly or through another function, to a function
    /// value, which may keep them without taking a reference.
    pub param_reaches_value: Vec<bool>,
}

/// True when `def`'s first declared parameter is the RECEIVER.
///
/// Keyed on the entry being a model method (`Model::method`) as well as on the
/// name: `crates/nsl-parser/src/decl.rs` accepts `self` as a parameter name in
/// ANY parameter list, including a top-level `fn`. Testing the name alone gave
/// `fn f(self, t)` an `arg_offset` of 1, so `param_is_captive("f", 0)` read the
/// flag for `t` — a silent off-by-one that could free an escaping argument.
pub(crate) fn has_self_param<R: Fn(Symbol) -> String>(
    key: &str,
    def: &FnDef,
    resolve: &R,
) -> bool {
    key.contains("::")
        && !key.contains('%')
        && def
            .params
            .first()
            .is_some_and(|p| resolve(p.name) == "self")
}

/// Which module each analysed body was written in, so a call written inside
/// it resolves the way that module's own compile resolves it.
///
/// Bodies not listed here belong to the module being compiled. A free
/// function of an imported module is keyed [`imported_key`]; the module
/// being compiled calls it by its bare name, which [`EscapeAnalysis`]
/// answers for once the analysis settles.
#[derive(Debug, Clone, Default)]
pub struct Modules {
    /// Analysis key -> the imported module whose source it is.
    pub module_of: HashMap<String, String>,
    /// Imported module -> the free functions it declares (name -> key).
    pub declares: HashMap<String, HashMap<String, String>>,
    /// Every free-function name an imported module declares: `Some(key)`
    /// when exactly one does, `None` when several do (such a call cannot be
    /// attributed, so it escapes everything).
    pub imported: HashMap<String, Option<String>>,
    /// Names the program declares: functions, struct and model
    /// constructors. A call to one of them is not a call to the builtin of
    /// that name, whether or not its body is analysed. A constructor keeps
    /// its arguments, and so may a function reached through `import *` from
    /// a module whose bodies this compile does not have.
    pub declared: HashSet<String>,
    /// Every field name a struct or model declares: `x.f(..)` may call the
    /// function held in field `f` rather than a method `f`.
    pub fields: HashSet<String>,
    /// The method names of imported models that have a decorator, whose
    /// bodies are not analysed.
    pub decorated_methods: HashSet<String>,
}

/// What is known of the static type of a method call's receiver.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Receiver {
    /// A model of this name.
    Model(String),
    /// A struct, which has fields and no methods.
    Struct,
    /// Neither: a tensor, list, dict, string, module and so on.
    Other,
    /// Nothing is known: an untyped value, or a body of an imported module.
    Unknown,
}

/// What passes between this compile's analysis and those of other modules.
/// A verdict is one flag per CALL argument (no `self`): the callee keeps
/// nothing of it and does not hand that very tensor back.
#[derive(Debug, Clone, Default)]
pub struct Proofs {
    /// What the compiles of earlier modules proved, by the keys this compile
    /// reaches their callees by: `Model::method`, [`imported_key`], and the
    /// bare name where a call written here reaches the function by it. A
    /// proven argument needs no verdict of this compile's own.
    pub imported: HashMap<String, Vec<bool>>,
    /// Those compiles' verdicts by the rules for list slots, by the same
    /// keys: an argument one of them found kept is not taken for read because
    /// this compile, without the types, reads the body as only reading it.
    pub refuted: HashMap<String, Vec<bool>>,
    /// The keys of the module being compiled.
    pub own: HashSet<String>,
    /// The keys to prove for the modules compiled after this one: functions
    /// and methods of this module that are called as written and not
    /// decorated.
    pub export: HashSet<String>,
}

/// The analysis key of free function `name` declared by imported `module`.
/// Never contains `::`, which marks a model method.
pub fn imported_key(module: &str, name: &str) -> String {
    format!("{name}@{module}")
}

impl Modules {
    /// Where a call to `name`, written in the body keyed `from`, goes:
    /// `Some(key)` for an analysed body, `None` for a builtin or an unknown
    /// callee. The second value says whether `name` may be a builtin — false
    /// when some imported module declares it, since then the call may go to
    /// that function instead.
    fn resolve_call(
        &self,
        defs: &HashMap<String, FnDef>,
        from: &str,
        name: &str,
    ) -> (Option<String>, bool) {
        // A function of a body is written where that body is.
        let from = from.split('%').next().unwrap_or(from);
        match self.module_of.get(from) {
            // Written in the module being compiled: its own functions are
            // declared last and win, then the imported ones by bare name.
            None => {
                if defs.contains_key(name) {
                    return (Some(name.to_string()), false);
                }
                match self.imported.get(name) {
                    Some(Some(key)) => (Some(key.clone()), false),
                    Some(None) => (None, false),
                    None => (None, !self.declared.contains(name)),
                }
            }
            // Written in an imported module: only that module's own functions
            // are certain to be the ones it calls. A name another imported
            // module declares might or might not be visible there, so it is
            // unknown.
            Some(module) => {
                if let Some(key) = self.declares.get(module).and_then(|d| d.get(name)) {
                    return (Some(key.clone()), false);
                }
                (
                    None,
                    !self.imported.contains_key(name) && !self.declared.contains(name),
                )
            }
        }
    }
}

/// Escape facts for every function and model method with a visible body.
///
/// Method keys are `"Model::method"`; free-function keys are the bare name,
/// or [`imported_key`] for a function of an imported module.
#[derive(Debug, Clone, Default)]
pub struct EscapeAnalysis {
    infos: HashMap<String, EscapeInfo>,
    /// The same by the rules for list slots; see the module documentation.
    slot_infos: HashMap<String, EscapeInfo>,
    /// [`Proofs::imported`].
    proven: HashMap<String, Vec<bool>>,
    /// The verdicts for the [`Proofs::export`] keys, for later modules.
    exported: HashMap<String, Vec<bool>>,
    /// [`Self::judges_nested_fns`], found once: it is asked for every argument.
    judges_nested: bool,
    enabled: bool,
}

/// Key for a model method.
pub fn method_key(model: &str, method: &str) -> String {
    format!("{model}::{method}")
}

impl EscapeAnalysis {
    /// Disabled analysis: every parameter escapes. Equivalent to the
    /// pre-analysis blanket refusal.
    pub fn disabled() -> Self {
        Self {
            infos: HashMap::new(),
            slot_infos: HashMap::new(),
            proven: HashMap::new(),
            exported: HashMap::new(),
            judges_nested: false,
            enabled: false,
        }
    }

    /// True when the parameter receiving ARGUMENT `arg_idx` of `callee` is
    /// PROVEN not to escape, so a fresh argument in that position may be
    /// released at statement end.
    ///
    /// `arg_idx` indexes the call site's argument list, which excludes a
    /// method receiver; the stored `arg_offset` bridges to declared-parameter
    /// indices.
    ///
    /// Returns false for every unknown callee, every out-of-range index, and
    /// whenever the analysis is disabled.
    pub fn param_is_captive(&self, callee: &str, arg_idx: usize) -> bool {
        self.enabled && Self::captive_in(&self.infos, callee, arg_idx)
    }

    /// True when `callee` is PROVEN to keep nothing of argument `arg_idx`, nor
    /// to hand that very tensor back, so a list may go on to release a slot it
    /// lent to the call. Stricter than [`Self::param_is_captive`]. Proven by
    /// the module that compiled `callee`, or by this compile's walk of it.
    pub fn param_only_reads(&self, callee: &str, arg_idx: usize) -> bool {
        let proven = || self.proven.get(callee).and_then(|reads| reads.get(arg_idx));
        self.enabled
            && (proven() == Some(&true) || Self::captive_in(&self.slot_infos, callee, arg_idx))
    }

    /// The verdicts of `callee` for the modules compiled after this one, if it
    /// is one of [`Proofs::export`]: one flag per call argument.
    pub(crate) fn proven_for_export(&self, callee: &str) -> Option<&[bool]> {
        self.exported.get(callee).map(Vec::as_slice)
    }

    /// [`Self::param_is_captive`], or proven by the stricter rules that free
    /// list slots. Those run a typed receiver's method from its own model
    /// however many models declare the name (every layer has a `forward`), so
    /// they prove more there. Only for a temporary that is a tensor: the
    /// stricter rules were not written for a `str`, list or dict one.
    pub fn temporary_is_captive(&self, callee: &str, arg_idx: usize) -> bool {
        self.param_is_captive(callee, arg_idx)
            || (!self.judges_nested_fns() && self.param_only_reads(callee, arg_idx))
    }

    /// Whether some body declares a function under a builtin's name. A call of
    /// that name anywhere else in the body is judged by the nested function,
    /// whatever it really reaches, so no answer about a callee can be trusted.
    pub(crate) fn judges_nested_fns(&self) -> bool {
        self.judges_nested
    }

    fn captive_in(infos: &HashMap<String, EscapeInfo>, callee: &str, arg_idx: usize) -> bool {
        match infos.get(callee) {
            // A variadic callee has no 1:1 argument-to-parameter mapping, so
            // the index would be meaningless. The walker already refuses these
            // (`arity_ok`); mirror it here so the two cannot disagree.
            Some(info) if info.variadic => false,
            Some(info) => info
                .param_escapes
                .get(arg_idx + info.arg_offset)
                .is_some_and(|esc| !esc),
            None => false,
        }
    }

    /// True when the argument `arg_idx` of `callee` may be handed on to a
    /// function value; see [`EscapeInfo::param_reaches_value`]. Also true for
    /// every argument when the analysis is disabled.
    pub fn param_reaches_value(&self, callee: &str, arg_idx: usize) -> bool {
        !self.enabled
            || self.infos.get(callee).is_some_and(|info| {
                info.param_reaches_value.get(arg_idx + info.arg_offset) == Some(&true)
            })
    }

    /// Number of analysed functions — used by tests and diagnostics.
    pub fn len(&self) -> usize {
        self.infos.len()
    }

    pub fn is_empty(&self) -> bool {
        self.infos.is_empty()
    }

    /// Iterate the analysed entries (diagnostics: `NSL_DEBUG_ESCAPE=1`).
    pub fn iter(&self) -> impl Iterator<Item = (&String, &EscapeInfo)> {
        self.infos.iter()
    }

    /// Run the analysis to a fixpoint.
    ///
    /// `defs` maps a call-site key (bare name, or `Model::method`) to that
    /// function's AST. `resolve` turns a `Symbol` into its source name.
    pub fn analyze<R>(defs: &HashMap<String, FnDef>, resolve: &R) -> Self
    where
        R: Fn(Symbol) -> String,
    {
        Self::analyze_in_modules(defs, &Modules::default(), resolve)
    }

    /// [`Self::analyze`] over bodies from several modules; see [`Modules`].
    /// No receiver of a method call is typed.
    pub fn analyze_in_modules<R>(
        defs: &HashMap<String, FnDef>,
        modules: &Modules,
        resolve: &R,
    ) -> Self
    where
        R: Fn(Symbol) -> String,
    {
        Self::analyze_typed(defs, modules, &|_| Receiver::Unknown, resolve)
    }

    /// [`Self::analyze_in_modules`] with what is known of each method call's
    /// receiver.
    pub fn analyze_typed<R>(
        defs: &HashMap<String, FnDef>,
        modules: &Modules,
        receiver: &dyn Fn(&Expr) -> Receiver,
        resolve: &R,
    ) -> Self
    where
        R: Fn(Symbol) -> String,
    {
        Self::analyze_with_proofs(defs, modules, &Proofs::default(), receiver, resolve)
    }

    /// [`Self::analyze_typed`] taking what other modules proved, and proving
    /// what later ones take; see [`Proofs`].
    pub fn analyze_with_proofs<R>(
        defs: &HashMap<String, FnDef>,
        modules: &Modules,
        proofs: &Proofs,
        receiver: &dyn Fn(&Expr) -> Receiver,
        resolve: &R,
    ) -> Self
    where
        R: Fn(Symbol) -> String,
    {
        if std::env::var("NSL_NO_ESCAPE_ANALYSIS").as_deref() == Ok("1") {
            return Self::disabled();
        }
        let judge = |rules, read_bounds| {
            Self::judge(defs, modules, proofs, receiver, resolve, rules, read_bounds)
        };
        let mut slot_infos = judge(Rules::Slot, true);
        let judges_nested = slot_infos.keys().any(|key| key.contains('%'));
        // A stricter verdict is not to be trusted where a nested function
        // stands in for a callee. There a name in a `range` bound still keeps
        // what it names: it can be all that does.
        if judges_nested {
            slot_infos = judge(Rules::Slot, false);
        }
        // A judge of its own, never seeded from the others: they take a
        // method of a receiver without a type by its name.
        let exported = if proofs.export.is_empty() || judges_nested {
            HashMap::new()
        } else {
            judge(Rules::Export, true)
                .into_iter()
                .filter(|(_, info)| !info.variadic)
                .map(|(key, info)| {
                    let reads = info.param_escapes[info.arg_offset..].iter().map(|esc| !esc);
                    (key, reads.collect())
                })
                .collect()
        };
        let mut analysis = Self {
            infos: judge(Rules::Temporary, false),
            slot_infos,
            proven: proofs.imported.clone(),
            exported,
            judges_nested,
            enabled: true,
        };
        if !judges_nested {
            let bounds_read = judge(Rules::Temporary, true);
            analysis.release_range_bounds(&bounds_read);
        }
        analysis
    }

    /// Release for a temporary what is kept only by a name in a `range` bound:
    /// a parameter that the same rules release once a bound that only reads
    /// counts for nothing (`bounds_read`), and that the stricter rules, which
    /// walk every part of a body, release as well.
    fn release_range_bounds(&mut self, bounds_read: &HashMap<String, EscapeInfo>) {
        for (key, info) in &mut self.infos {
            let (Some(read), Some(slot)) = (bounds_read.get(key), self.slot_infos.get(key)) else {
                continue;
            };
            for (i, kept) in info.param_escapes.iter_mut().enumerate() {
                *kept &= read.param_escapes[i] || slot.param_escapes[i];
            }
        }
    }

    /// The facts of every body by one set of rules; under [`Rules::Export`],
    /// of the [`Proofs::export`] bodies alone. With `read_bounds`, a
    /// comprehension's `range` that only reads its bounds keeps nothing of
    /// what they name.
    fn judge<R>(
        defs: &HashMap<String, FnDef>,
        modules: &Modules,
        proofs: &Proofs,
        receiver: &dyn Fn(&Expr) -> Receiver,
        resolve: &R,
        rules: Rules,
        read_bounds: bool,
    ) -> HashMap<String, EscapeInfo>
    where
        R: Fn(Symbol) -> String,
    {
        let strict = rules != Rules::Temporary;
        let walked = |key: &str| rules != Rules::Export || proofs.export.contains(key);
        let mut nested = HashMap::new();
        if strict {
            for (key, def) in defs {
                builtin_named_fns(key, &def.body, resolve, &mut nested);
            }
        }
        let with_nested = if nested.is_empty() {
            Cow::Borrowed(defs)
        } else {
            nested.extend(defs.iter().map(|(k, f)| (k.clone(), f.clone())));
            Cow::Owned(nested)
        };
        let defs: &HashMap<String, FnDef> = &with_nested;

        // Optimistic start: assume nothing escapes, then only ever add.
        let mut infos: HashMap<String, EscapeInfo> = defs
            .iter()
            .filter(|(k, _)| walked(k))
            .map(|(k, f)| {
                (
                    k.clone(),
                    EscapeInfo {
                        param_escapes: vec![false; f.params.len()],
                        arg_offset: usize::from(has_self_param(k, f, resolve)),
                        variadic: f.params.iter().any(|p| p.is_variadic),
                        param_reaches_value: vec![false; f.params.len()],
                    },
                )
            })
            .collect();

        // Monotone fixpoint. Bounded by (#params) flips plus one settling
        // pass, but keep a hard cap so a pathological input cannot spin.
        let cap = 2 * defs.values().map(|f| f.params.len()).sum::<usize>() + 2;
        for _ in 0..cap.max(2) {
            let mut changed = false;
            for (key, def) in defs.iter().filter(|(key, _)| walked(key)) {
                let mut walker = Walker {
                    resolve,
                    defs,
                    infos: &infos,
                    modules,
                    proofs,
                    closed: rules == Rules::Export,
                    receiver,
                    key: key.as_str(),
                    bound: bound_names(&def.body),
                    nested_fns: nested_fn_names(&def.body),
                    params: def
                        .params
                        .iter()
                        .enumerate()
                        .map(|(i, p)| (p.name, i))
                        .collect(),
                    aliases: HashMap::new(),
                    escaped: HashSet::new(),
                    reaches_value: HashSet::new(),
                    backwards: false,
                    strict,
                    read_bounds,
                };
                // Intra-body fixpoint. A store can precede the assignment that
                // taints the stored symbol — the loop-carried
                //     for i in ...:  self.last = cur;  cur = x
                // publishes iteration N-1's value, so `cur` must be seen as
                // aliasing `x` at a statement TEXTUALLY BEFORE the assignment
                // that makes it so.
                //
                // A fixed two passes cannot do this while `aliases` updates
                // are strong: pass 2 re-executes `let cur = zeros([4])` and
                // wipes what pass 1 learned. Updates are therefore WEAK
                // (union, `taint_binding`), which makes `aliases` grow
                // monotonically, so iterating until it stops growing is a real
                // fixpoint. Weak updates only ever over-approximate aliasing,
                // which over-approximates escapes — the safe direction.
                //
                // It ends because every pass but the last adds to one of
                // finite sets. Stopping it early reports a parameter at the
                // far end of a long chain of assignments as not kept, which
                // the rules for temporaries still do after nine passes.
                //
                // Strict passes alternate between source order and the
                // reverse: a pass carries an alias along a whole chain that
                // runs its way, and only one link of a chain that runs the
                // other, so a long reversed chain took one pass per link.
                let mut passes = 0;
                loop {
                    let before_aliases: usize =
                        walker.aliases.values().map(|t| t.len()).sum();
                    let before_escaped = walker.escaped.len();
                    let before_reaching = walker.reaches_value.len();
                    walker.walk_block(&def.body);
                    walker.backwards = strict && !walker.backwards;
                    passes += 1;
                    let after_aliases: usize =
                        walker.aliases.values().map(|t| t.len()).sum();
                    if (after_aliases == before_aliases
                        && walker.escaped.len() == before_escaped
                        && walker.reaches_value.len() == before_reaching)
                        || (!strict && passes > 8)
                    {
                        break;
                    }
                }
                let found: Vec<usize> = walker.escaped.iter().copied().collect();
                let reaching: Vec<usize> = walker.reaches_value.iter().copied().collect();
                drop(walker);
                let cur = infos.get_mut(key).expect("key seeded above");
                for idx in found {
                    if idx < cur.param_escapes.len() && !cur.param_escapes[idx] {
                        cur.param_escapes[idx] = true;
                        changed = true;
                    }
                }
                for idx in reaching {
                    if idx < cur.param_reaches_value.len() && !cur.param_reaches_value[idx] {
                        cur.param_reaches_value[idx] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // The module being compiled calls an imported function by its bare
        // name. Its own functions keep theirs.
        for (name, key) in &modules.imported {
            if let Some(key) = key
                && !defs.contains_key(name)
                && let Some(info) = infos.get(key).cloned()
            {
                infos.insert(name.clone(), info);
            }
        }

        infos
    }
}

/// The rules a body is judged by; see the module documentation.
#[derive(Clone, Copy, PartialEq)]
enum Rules {
    /// For releasing a temporary.
    Temporary,
    /// For releasing what a list slot holds.
    Slot,
    /// For [`Proofs::export`]: those for a slot, following a call only where
    /// it names its callee exactly.
    Export,
}

/// What a builtin that keeps none of its arguments does with them.
#[derive(PartialEq)]
enum BuiltinEffect {
    /// Reads them; the result is unrelated to every one of them.
    Reads,
    /// May hand an argument straight back, so the result aliases it.
    MayReturnArgument,
}

/// `None` for a name whose arguments it may keep (or that is not listed).
fn builtin_effect(name: &str) -> Option<BuiltinEffect> {
    match name {
        // `contiguous`, `unsqueeze`, `cast_like` and `half_to_f32` hold a count
        // on their source; `str` of a string and `int` of a tensor are their
        // argument itself. `max` / `min` of strings hand back one of them.
        "contiguous" | "unsqueeze" | "cast_like" | "half_to_f32" | "int" | "float" | "str"
        | "bool" | "max" | "min" => {
            Some(BuiltinEffect::MayReturnArgument)
        }
        "print" | "len" => Some(BuiltinEffect::Reads),
        _ if crate::expr::builtin_returns_owned_ref(name) => Some(BuiltinEffect::Reads),
        _ => None,
    }
}

/// Whether the builtin `name` keeps none of its arguments.
pub(crate) fn keeps_no_argument(name: &str) -> bool {
    builtin_effect(name).is_some()
}

/// Whether the builtin `name` may hand an argument straight back.
pub(crate) fn may_return_argument(name: &str) -> bool {
    builtin_effect(name) == Some(BuiltinEffect::MayReturnArgument)
}

/// Every name a pattern inside `body` binds.
pub(crate) fn bound_names(body: &Block) -> HashSet<Symbol> {
    struct Bound(HashSet<Symbol>);
    impl Visitor for Bound {
        fn visit_pattern(&mut self, pattern: &Pattern) {
            crate::dict_lifetime::collect_pattern_syms(pattern, &mut self.0);
        }
    }
    let mut bound = Bound(HashSet::new());
    walk_block(&mut bound, body);
    bound.0
}

/// The names of the functions defined inside `body`.
fn nested_fn_names(body: &Block) -> HashSet<Symbol> {
    struct Nested(HashSet<Symbol>);
    impl Visitor for Nested {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if let StmtKind::FnDef(def) = &stmt.kind {
                self.0.insert(def.name);
            }
            walk_stmt(self, stmt);
        }
    }
    let mut nested = Nested(HashSet::new());
    walk_block(&mut nested, body);
    nested.0
}

/// The functions defined in `body` itself, not in a function of it.
fn direct_fns(body: &Block) -> Vec<FnDef> {
    struct Direct(Vec<FnDef>);
    impl Visitor for Direct {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match &stmt.kind {
                StmtKind::FnDef(def) => self.0.push(def.clone()),
                _ => walk_stmt(self, stmt),
            }
        }
    }
    let mut direct = Direct(Vec::new());
    walk_block(&mut direct, body);
    direct.0
}

/// Add to `out` the functions of `body` that are named like a builtin, keyed
/// `{key}%{name}`, and theirs. A call of one is judged by its body: judged as
/// the builtin it would release what the function keeps, and judged as any
/// other value it would keep what the function only reads. Two of one name
/// are left out, so a call of either stays a call of a value.
fn builtin_named_fns(
    key: &str,
    body: &Block,
    resolve: &dyn Fn(Symbol) -> String,
    out: &mut HashMap<String, FnDef>,
) {
    let fns = direct_fns(body);
    for def in &fns {
        let name = resolve(def.name);
        let builtin = builtin_effect(&name).is_some() || matches!(name.as_str(), "map" | "filter");
        if builtin && fns.iter().filter(|f| f.name == def.name).count() == 1 {
            let inner = format!("{key}%{name}");
            builtin_named_fns(&inner, &def.body, resolve, out);
            out.insert(inner, def.clone());
        }
    }
}

/// Which parameters a value may alias. Empty = aliases nothing (a fresh value).
type Taint = HashSet<usize>;

struct Walker<'a, R: Fn(Symbol) -> String> {
    resolve: &'a R,
    defs: &'a HashMap<String, FnDef>,
    infos: &'a HashMap<String, EscapeInfo>,
    modules: &'a Modules,
    proofs: &'a Proofs,
    /// Follow a call only to a builtin, to a [`Proofs::export`] key, or to
    /// what an earlier module proved, each named exactly.
    closed: bool,
    receiver: &'a dyn Fn(&Expr) -> Receiver,
    /// The key of the body being walked.
    key: &'a str,
    /// Every name a pattern in the walked body binds (locals, loop and match
    /// variables): a call to one of them is a call to that value, not to a
    /// builtin of the same name.
    bound: HashSet<Symbol>,
    /// Functions defined inside the walked body, which are called as values.
    nested_fns: HashSet<Symbol>,
    /// Parameter symbol -> declared index.
    params: HashMap<Symbol, usize>,
    /// Local symbol -> the parameters it may alias.
    aliases: HashMap<Symbol, Taint>,
    /// Parameter indices found to escape.
    escaped: HashSet<usize>,
    /// Parameter indices passed on to a function value.
    reaches_value: HashSet<usize>,
    /// Whether this pass takes the statements of a block last first.
    backwards: bool,
    /// Judge for a list slot rather than for a temporary.
    strict: bool,
    /// A comprehension's `range` that only reads its bounds keeps nothing.
    read_bounds: bool,
}

impl<R: Fn(Symbol) -> String> Walker<'_, R> {
    fn escape_all(&mut self, t: &Taint) {
        for &i in t {
            self.escaped.insert(i);
        }
    }

    /// WEAK update: a symbol accumulates every taint it is ever bound to,
    /// never loses one.
    ///
    /// A strong update (`insert`, replacing the old taint) is unsound here for
    /// two independent reasons:
    ///   * branches — `if c: v = t` / `else: v = fresh()` walked in sequence
    ///     let the last branch clobber the first, so a later `self.buf = v`
    ///     saw an empty taint and `t` was never marked escaping;
    ///   * loops — the body is walked repeatedly to a fixpoint, and a strong
    ///     update re-executing `let cur = zeros(...)` wipes what the previous
    ///     pass learned, so a loop-carried alias never converges.
    ///
    /// Weak updates only over-approximate aliasing, which over-approximates
    /// escapes: the safe direction (a spurious escape costs a leak; a missed
    /// escape costs a use-after-free).
    fn taint_binding(&mut self, sym: Symbol, t: Taint) {
        if t.is_empty() {
            self.aliases.entry(sym).or_default();
            return;
        }
        self.aliases.entry(sym).or_default().extend(t);
    }

    fn walk_block(&mut self, b: &Block) {
        if self.backwards {
            b.stmts.iter().rev().for_each(|s| self.walk_stmt(s));
        } else {
            b.stmts.iter().for_each(|s| self.walk_stmt(s));
        }
    }

    fn walk_stmt(&mut self, s: &Stmt) {
        match &s.kind {
            StmtKind::VarDecl {
                pattern,
                value: Some(v),
                ..
            } => {
                let t = self.taint_of(v);
                if let nsl_ast::pattern::PatternKind::Ident(sym) = &pattern.kind {
                    self.taint_binding(*sym, t);
                } else if !t.is_empty() {
                    // Destructuring an aliasing value: the parts may alias it
                    // and we do not track them — escape conservatively.
                    self.escape_all(&t);
                }
            }

            StmtKind::Assign { target, value, .. } => {
                let t = self.taint_of(value);
                // `xs[f(p)] = v` runs `f` too, and it may keep `p`.
                if self.strict && !matches!(target.kind, ExprKind::Ident(_)) {
                    self.visit_reads(target);
                }
                match &target.kind {
                    ExprKind::Ident(sym) => {
                        // Rebinding a local: it may now ALSO alias whatever the
                        // RHS did (weak — see taint_binding).
                        self.taint_binding(*sym, t);
                    }
                    // `self.buf = p` / `xs[i] = p` — the store outlives the call.
                    ExprKind::MemberAccess { .. } | ExprKind::Subscript { .. } => {
                        self.escape_all(&t);
                    }
                    _ => self.escape_all(&t),
                }
            }

            StmtKind::Return(Some(e)) => {
                let t = self.taint_of(e);
                self.escape_all(&t);
            }

            StmtKind::If {
                condition,
                then_block,
                elif_clauses,
                else_block,
            } => {
                self.visit_reads(condition);
                self.walk_block(then_block);
                for (c, b) in elif_clauses {
                    self.visit_reads(c);
                    self.walk_block(b);
                }
                if let Some(b) = else_block {
                    self.walk_block(b);
                }
            }

            StmtKind::For {
                pattern,
                iterable,
                body,
            } => {
                // Iterating an aliasing container hands out aliasing elements
                // we do not track — escape conservatively.
                let t = self.taint_of(iterable);
                if !t.is_empty() {
                    self.escape_all(&t);
                }
                if let nsl_ast::pattern::PatternKind::Ident(sym) = &pattern.kind {
                    // The loop variable is a fresh borrow of a container
                    // element each iteration; it does not alias a parameter
                    // unless the ITERABLE did, which is escaped above.
                    self.aliases.entry(*sym).or_default();
                }
                self.walk_block(body);
            }

            StmtKind::While { condition, body } => {
                self.visit_reads(condition);
                self.walk_block(body);
            }

            StmtKind::WhileLet { pattern, expr, body } => {
                let t = self.taint_of(expr);
                if let nsl_ast::pattern::PatternKind::Ident(sym) = &pattern.kind {
                    self.taint_binding(*sym, t);
                } else {
                    self.escape_all(&t);
                }
                self.walk_block(body);
            }

            StmtKind::Match { subject, arms } => {
                let t = self.taint_of(subject);
                // Pattern bindings alias the subject and are not tracked.
                self.escape_all(&t);
                for arm in arms {
                    if let Some(g) = &arm.guard {
                        self.visit_reads(g);
                    }
                    self.walk_block(&arm.body);
                }
            }

            StmtKind::Expr(e) => self.visit_reads(e),

            StmtKind::Decorated { decorators, stmt } => {
                if self.strict {
                    for arg in decorators.iter().filter_map(|d| d.args.as_ref()).flatten() {
                        self.visit_reads(&arg.value);
                    }
                }
                self.walk_stmt(stmt);
            }

            // Nested DEFINITIONS introduce their own scope and cannot capture
            // an enclosing parameter, so there is genuinely nothing to taint.
            StmtKind::FnDef(_)
            | StmtKind::ModelDef(_)
            | StmtKind::StructDef(_)
            | StmtKind::EnumDef(_)
            | StmtKind::KernelDef(_)
            | StmtKind::DatasetDef(_)
            | StmtKind::DatatypeDef(_)
            | StmtKind::Import(_)
            | StmtKind::FromImport(_)
            | StmtKind::Break
            | StmtKind::Continue
            | StmtKind::Return(None)
            | StmtKind::VarDecl { value: None, .. } => {}

            // Block STATEMENTS are a different matter. `train(...)`,
            // `grad(...)`, `distill(...)`, `quant(...)` and `serve` bodies are
            // compiled against the ENCLOSING FuncState, so they can and do
            // reference the enclosing function's locals and parameters. An
            // earlier version of this arm asserted the opposite and skipped
            // them, which made every escape inside such a block invisible.
            // We do not model their control flow — fail CLOSED: anything they
            // mention escapes.
            _ => {
                // We do not descend into these bodies (they are typed block
                // structs, not plain `Block`s in a uniform position). Escape
                // every parameter: the only sound answer for a construct we
                // do not model.
                let all: Taint = self.params.values().copied().collect();
                self.escape_all(&all);
            }
        }
    }

    /// Walk a block and return the taint of its RESULT — the trailing
    /// expression statement, which is what a block/match-arm expression
    /// evaluates to.
    fn block_result_taint(&mut self, b: &Block) -> Taint {
        let mut out = Taint::new();
        for (i, st) in b.stmts.iter().enumerate() {
            let is_last = i + 1 == b.stmts.len();
            if is_last && let StmtKind::Expr(e) = &st.kind {
                out.extend(self.taint_of(e));
                continue;
            }
            self.walk_stmt(st);
        }
        out
    }

    /// Visit an expression purely for its escaping side effects, discarding
    /// the resulting taint (statement position, condition position, ...).
    fn visit_reads(&mut self, e: &Expr) {
        let _ = self.taint_of(e);
    }

    /// Compute which parameters `e` may alias, recording any escapes it causes.
    fn taint_of(&mut self, e: &Expr) -> Taint {
        match &e.kind {
            ExprKind::Ident(sym) => self.taint_of_name(*sym),

            ExprKind::Paren(inner) => self.taint_of(inner),

            // Reading a field of an aliasing object yields the FIELD's storage,
            // not the object's, so the chain breaks. The object is only read.
            ExprKind::MemberAccess { object, member } => {
                // `p.T` of a vector is the vector itself.
                if self.strict && (self.resolve)(*member) == "T" {
                    return self.taint_of(object);
                }
                self.visit_reads(object);
                Taint::new()
            }

            // Subscripting may produce a view — keep the taint.
            ExprKind::Subscript { object, index } => {
                let t = self.taint_of(object);
                self.visit_subscript(index);
                t
            }

            // Fresh-result operations. Operands are read only.
            ExprKind::BinaryOp { left, right, .. } => {
                self.visit_reads(left);
                self.visit_reads(right);
                Taint::new()
            }
            ExprKind::UnaryOp { operand, .. } => {
                self.visit_reads(operand);
                Taint::new()
            }
            // `x |> f` and `x |> f(a)` lower to a REAL call with the piped
            // value as ARGUMENT 0 (see expr/mod.rs's Pipe lowering, which
            // builds `arg_vals = vec![left_val]` and then appends the RHS
            // call's own args). Treating this like a binary op discarded the
            // piped value's taint AND never consulted the callee's escape
            // facts for it — so `u |> keep(c)`, where `keep` stores its first
            // parameter into a model field, reported `u` captive.
            ExprKind::Pipe { left, right } => {
                let (callee, rest): (&Expr, &[nsl_ast::expr::Arg]) = match &right.kind {
                    ExprKind::Call { callee, args } => (callee.as_ref(), args.as_slice()),
                    // `x |> f` — the RHS is the callee itself.
                    _ => (right.as_ref(), &[]),
                };
                // A piped list is built like any other, which holds what is
                // put in it: walk it as one, here and only here. Walking it
                // again as an argument doubled the work at each level of
                // `[[x] |> f] |> f`. A list aliases no parameter, so what
                // stands for it as the argument need not either.
                let piped = if matches!(left.kind, ExprKind::ListLiteral(_)) {
                    self.visit_reads(left);
                    Expr {
                        kind: ExprKind::NoneLiteral,
                        span: left.span,
                        id: left.id,
                    }
                } else {
                    (**left).clone()
                };
                let mut args: Vec<nsl_ast::expr::Arg> = Vec::with_capacity(rest.len() + 1);
                args.push(nsl_ast::expr::Arg {
                    name: None,
                    value: piped,
                    span: left.span,
                });
                args.extend(rest.iter().cloned());
                self.taint_of_call(callee, &args)
            }

            ExprKind::Call { callee, args } => self.taint_of_call(callee, args),

            // Aggregates hold references that can outlive the call.
            ExprKind::ListLiteral(items) | ExprKind::TupleLiteral(items) => {
                for it in items {
                    let t = self.taint_of(it);
                    self.escape_all(&t);
                }
                Taint::new()
            }
            ExprKind::DictLiteral(pairs) => {
                for (k, v) in pairs {
                    let tk = self.taint_of(k);
                    self.escape_all(&tk);
                    let tv = self.taint_of(v);
                    self.escape_all(&tv);
                }
                Taint::new()
            }

            // A lambda body can outlive the call frame; anything it mentions
            // escapes, wherever in it that is.
            ExprKind::Lambda { body, .. } => {
                let t = if self.strict {
                    self.taint_of_mentions(body, true)
                } else {
                    self.mentioned_params_expr(body)
                };
                self.escape_all(&t);
                Taint::new()
            }

            // Branch joins: the result may alias either arm.
            ExprKind::IfExpr {
                condition,
                then_expr,
                else_expr,
            } => {
                self.visit_reads(condition);
                let mut t = self.taint_of(then_expr);
                t.extend(self.taint_of(else_expr));
                t
            }

            // The RESULT of a match/block expression is whatever its arms
            // produce. Returning an empty taint here lost a parameter handed
            // straight back by one arm (`case 0 => t`), so a later
            // `self.buf = v` recorded nothing.

            ExprKind::BlockExpr(b) => self.block_result_taint(b),

            // The list holds its elements, and everything an iterable or the
            // element names counts as put into it. Strictly, each part is
            // walked as well: a call in one of them may keep what it is given.
            ExprKind::ListComp {
                element,
                generators,
            } => {
                for g in generators {
                    // A `range` that only reads its bounds puts nothing in the
                    // list and keeps nothing: it is judged as a `for` judges it.
                    let t = if self.read_bounds && self.is_read_only_range(&g.iterable) {
                        self.taint_of(&g.iterable)
                    } else {
                        self.taint_of_comprehended(&g.iterable)
                    };
                    self.escape_all(&t);
                    if self.strict {
                        for condition in &g.conditions {
                            self.visit_reads(condition);
                        }
                    }
                }
                let t = self.taint_of_comprehended(element);
                self.escape_all(&t);
                Taint::new()
            }

            ExprKind::Range { start, end, .. } => {
                if let Some(s) = start {
                    self.visit_reads(s);
                }
                if let Some(en) = end {
                    self.visit_reads(en);
                }
                Taint::new()
            }


            ExprKind::FString(parts) => {
                for p in parts {
                    if let nsl_ast::expr::FStringPart::Expr(ex) = p {
                        self.visit_reads(ex);
                    }
                }
                Taint::new()
            }

            // Literals, SelfRef and Error carry no operands, so an empty
            // taint is exact for them. Everything else that might be added to
            // ExprKind later must fail CLOSED, matching the documented
            // posture: over-approximate by treating every parameter the
            // expression mentions as aliased AND escaping.
            ExprKind::IntLiteral(_)
            | ExprKind::FloatLiteral(_)
            | ExprKind::StringLiteral(_)
            | ExprKind::BoolLiteral(_)
            | ExprKind::NoneLiteral
            | ExprKind::Error => Taint::new(),

            // `self` in a body parses as SelfRef, NOT as `Ident(self_sym)`, so
            // a parameter spelled `self` would otherwise never be tainted.
            ExprKind::SelfRef => self.taint_of_self(),
            // NO catch-all arm, deliberately. This match is EXHAUSTIVE over
            // `ExprKind`, so adding a variant is a COMPILE ERROR here rather
            // than a silently missed escape — a stronger guarantee than the
            // fail-closed default the module doc describes for the places
            // exhaustiveness is not available. Do not add a `_` arm.
        }
    }

    fn visit_subscript(&mut self, k: &SubscriptKind) {
        match k {
            SubscriptKind::Index(e) => self.visit_reads(e),
            SubscriptKind::Slice { lower, upper, step } => {
                for e in [lower, upper, step].into_iter().flatten() {
                    self.visit_reads(e);
                }
            }
            SubscriptKind::MultiDim(parts) => {
                for p in parts {
                    self.visit_subscript(p);
                }
            }
        }
    }

    /// The key of the function named like a builtin that a call of `name`
    /// runs: one of the walked body, or that body itself, calling itself.
    fn builtin_named(&self, name: &str) -> Option<String> {
        let inner = format!("{}%{name}", self.key);
        if self.defs.contains_key(&inner) {
            return Some(inner);
        }
        let (_, own) = self.key.rsplit_once('%')?;
        (own == name).then(|| self.key.to_string())
    }

    /// Whether a call of the name `sym` calls a value: a parameter or a
    /// local of the walked body, or a function defined in it.
    fn is_value_name(&self, sym: Symbol) -> bool {
        self.params.contains_key(&sym)
            || self.bound.contains(&sym)
            || self.nested_fns.contains(&sym)
    }

    /// Whether a call of the name `sym` is not taken for a call of the builtin.
    /// For a temporary a function defined in the body does not count.
    fn hides_builtin(&self, sym: Symbol) -> bool {
        self.params.contains_key(&sym)
            || self.bound.contains(&sym)
            || (self.strict && self.nested_fns.contains(&sym))
    }

    /// Whether `object` is reached from a name nothing in the walked body
    /// binds, such as a module alias.
    fn is_outside_name(&self, object: &Expr) -> bool {
        match &object.kind {
            ExprKind::Ident(sym) => !self.is_value_name(*sym),
            ExprKind::Paren(inner) | ExprKind::MemberAccess { object: inner, .. } => {
                self.is_outside_name(inner)
            }
            _ => false,
        }
    }

    /// The parameter `sym` is, or those it may alias. Strictly, both: a
    /// parameter that has been reassigned (`a = b`) holds another one's value.
    fn taint_of_name(&self, sym: Symbol) -> Taint {
        if !self.strict
            && let Some(&idx) = self.params.get(&sym)
        {
            return Taint::from([idx]);
        }
        let mut t = self.aliases.get(&sym).cloned().unwrap_or_default();
        t.extend(self.params.get(&sym).copied());
        t
    }

    fn taint_of_self(&self) -> Taint {
        self.params
            .keys()
            .find(|sym| (self.resolve)(**sym) == "self")
            .map(|&sym| self.taint_of_name(sym))
            .unwrap_or_default()
    }

    /// The parameters behind the receivers of the `.to()` calls whose results
    /// `e` may evaluate to.
    fn cast_receivers(&mut self, e: &Expr) -> Taint {
        match &e.kind {
            ExprKind::Paren(inner) => self.cast_receivers(inner),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                let mut t = self.cast_receivers(then_expr);
                t.extend(self.cast_receivers(else_expr));
                t
            }
            ExprKind::BlockExpr(block) => match block.stmts.last().map(|s| &s.kind) {
                Some(StmtKind::Expr(last)) => self.cast_receivers(last),
                _ => Taint::new(),
            },
            ExprKind::Call { callee, .. } => match &callee.kind {
                ExprKind::MemberAccess { object, member } if (self.resolve)(*member) == "to" => {
                    let mut t = self.taint_of(object);
                    t.extend(self.cast_receivers(object));
                    t
                }
                _ => Taint::new(),
            },
            _ => Taint::new(),
        }
    }

    /// The body `object.m(..)` runs, if a method of that name can be the one,
    /// whether the call may instead be to the function held in a field, and
    /// whether the body is the one called for certain (a model's, by the
    /// receiver's type, not taken by name).
    ///
    /// Only a model has methods. Where the receiver is not typed and no field
    /// has the name, it is taken for the method only one model declares.
    ///
    /// Strictly, a known receiver runs its model's method however many others
    /// declare the name (a model's name is unique in a program, and the
    /// compiled call is picked by the same pair); an untyped one is not taken
    /// for another model's method where the name may be a decorated imported
    /// model's, or where it may be a module, whose function of that name is
    /// another one. For a temporary a known receiver's method is taken only
    /// where one model declares the name. For export no method is taken by
    /// name.
    fn method_call(&self, object: &Expr, m: &str) -> (Option<String>, bool, bool) {
        let mut receiver = (self.receiver)(object);
        // The types of an imported body are not known, but `self` is.
        if receiver == Receiver::Unknown
            && matches!(object.kind, ExprKind::SelfRef)
            && !self.key.contains('%')
            && let Some((model, _)) = self.key.split_once("::")
        {
            receiver = Receiver::Model(model.to_string());
        }
        let unique = || {
            if self.strict && self.modules.decorated_methods.contains(m) {
                return None;
            }
            let suffix = method_key("", m);
            let mut found = self.defs.keys().filter(|k| k.ends_with(&suffix));
            match (found.next(), found.next()) {
                (Some(key), None) => Some(key.clone()),
                _ => None,
            }
        };
        let stored = self.modules.fields.contains(m);
        match receiver {
            Receiver::Model(model) => {
                let own = method_key(&model, m);
                if !self.strict {
                    let field_call = stored && !self.defs.contains_key(&own);
                    (unique().filter(|key| *key == own), field_call, false)
                } else if self.defs.contains_key(&own) && (!self.closed || self.exportable(&own)) {
                    (Some(own), false, true)
                } else {
                    (None, stored && !self.defs.contains_key(&own), false)
                }
            }
            Receiver::Struct => (None, true, false),
            Receiver::Other => (None, false, false),
            Receiver::Unknown if stored => (None, true, false),
            Receiver::Unknown if self.closed => (None, false, false),
            Receiver::Unknown if self.strict && self.is_outside_name(object) => {
                (None, false, false)
            }
            Receiver::Unknown => (unique(), false, false),
        }
    }

    /// Whether the export rules may follow a call to `key`.
    fn exportable(&self, key: &str) -> bool {
        self.proofs.export.contains(key) || self.proofs.imported.contains_key(key)
    }

    /// The key a call of the plain name `sym` reaches for certain, `key` being
    /// what the module's rules resolve it to: `None` for a call of a value.
    /// A function this module has no body of goes by its bare name, from a
    /// body of this module's own, where an earlier module proved something of
    /// it.
    fn named_callee(&self, sym: Symbol, name: &str, key: Option<String>) -> Option<String> {
        if self.is_value_name(sym) {
            return None;
        }
        let bodiless = || {
            let from = self.key.split('%').next().unwrap_or(self.key);
            (self.proofs.own.contains(from)
                && self.modules.imported.get(name) != Some(&None)
                && self.proofs.imported.contains_key(name))
            .then(|| name.to_string())
        };
        key.or_else(bodiless).filter(|key| !self.closed || self.exportable(key))
    }

    fn taint_of_call(&mut self, callee: &Expr, args: &[nsl_ast::expr::Arg]) -> Taint {
        // Resolve the callee to an analysis key and, for method calls, to the
        // receiver expression.
        // For a plain call, `called` is the name as written and `key` the body
        // it reaches, if analysed; `maybe_builtin` is false when an imported
        // function of that name could be the callee.
        let mut called: Option<String> = None;
        let mut maybe_builtin = false;
        let mut field_call = false;
        // Whether `key` is the body called for certain.
        let mut exact = false;
        let (key, method_name, receiver): (Option<String>, Option<String>, Option<&Expr>) =
            match &callee.kind {
                ExprKind::Ident(sym) => {
                    let name = (self.resolve)(*sym);
                    let (mut key, builtin) = self.modules.resolve_call(self.defs, self.key, &name);
                    maybe_builtin = builtin;
                    if self.strict {
                        let named = self.named_callee(*sym, &name, key.clone());
                        exact = named.is_some();
                        if self.closed {
                            key = named;
                        } else {
                            key = key.or(named);
                        }
                    }
                    called = Some(name);
                    (key, None, None)
                }
                ExprKind::MemberAccess { object, member } => {
                    let m = (self.resolve)(*member);
                    let key;
                    (key, field_call, exact) = self.method_call(object, &m);
                    (key, Some(m), Some(object.as_ref()))
                }
                // `make(p)(x)`, `fs[f(p)](x)`: the callee runs as well.
                _ => {
                    if self.strict {
                        self.visit_reads(callee);
                    }
                    (None, None, None)
                }
            };

        // A function of this body named like a builtin is the one called.
        let nested = match &callee.kind {
            ExprKind::Ident(sym)
                if self.strict
                    && !self.params.contains_key(sym)
                    && !self.bound.contains(sym) =>
            {
                called.as_deref().and_then(|name| self.builtin_named(name))
            }
            _ => None,
        };
        let key = nested.clone().or(key);

        // The receiver is read; if the method is alias-preserving its taint
        // flows to the result.
        let recv_taint = receiver.map(|r| self.taint_of(r)).unwrap_or_default();

        let name_for_blacklist = method_name
            .clone()
            .or_else(|| called.clone())
            .unwrap_or_default();
        let is_retaining = RETAINING_BUILTINS.contains(&name_for_blacklist.as_str());

        // `map` and `filter` call the function they are given and drop it.
        // Elements of the list can end up in the result.
        if let ExprKind::Ident(sym) = &callee.kind
            && maybe_builtin
            && nested.is_none()
            && !self.hides_builtin(*sym)
            && matches!(called.as_deref(), Some("map" | "filter"))
            && let [function, list] = args
        {
            self.visit_reads(&function.value);
            let t = self.taint_of(&list.value);
            self.escape_all(&t);
            return Taint::new();
        }

        // Some builtins only read their arguments, so none of them escapes
        // through the call. Without this, `fn l(p): return mean(p)` made `p`
        // escape, and every caller stranded the tensor it passed — one per
        // training step for a loss written that way. The name must not be a
        // function anywhere in reach (that one is the callee) or a value of
        // the walked body (a lambda bound to `exp`, or a function defined
        // there, is called instead of the builtin).
        if let ExprKind::Ident(sym) = &callee.kind
            && maybe_builtin
            && nested.is_none()
            && !is_retaining
            && !self.hides_builtin(*sym)
            && let Some(effect) = called.as_deref().and_then(builtin_effect)
        {
            // These copy from a list written as their argument, which is
            // freed with the call: its items are only read.
            let copies =
                self.strict && matches!(called.as_deref(), Some("stack" | "tensor_cat"));
            let mut result = Taint::new();
            for (i, a) in args.iter().enumerate() {
                if copies
                    && i == 0
                    && let ExprKind::ListLiteral(items) = &a.value.kind
                {
                    for item in items {
                        self.visit_reads(item);
                    }
                    continue;
                }
                let t = self.taint_of(&a.value);
                if effect == BuiltinEffect::MayReturnArgument {
                    result.extend(t);
                }
            }
            return result;
        }

        // Decide each argument. Argument indices exclude a method receiver,
        // which the parser DOES materialise as `params[0]` named "self", so
        // shift by the same offset the public query uses.
        let known: Option<&EscapeInfo> = key.as_deref().and_then(|k| self.infos.get(k));
        let offset = known.map(|i| i.arg_offset).unwrap_or(0);
        let arity_ok = key
            .as_deref()
            .and_then(|k| self.defs.get(k))
            .is_some_and(|d| {
                d.params.len() == args.len() + offset
                    && !d.params.iter().any(|p| p.is_variadic)
            });

        // A function value: a parameter or local, a function defined in this
        // body, or whatever an expression such as `fs[0]` evaluates to.
        let through_value = match &callee.kind {
            ExprKind::Ident(sym) => nested.is_none() && self.is_value_name(*sym),
            ExprKind::MemberAccess { .. } => field_call,
            _ => true,
        };

        // What the module that compiled the callee proved, which stands for
        // this compile's walk of its body, and what it did not.
        let named = key.as_deref().filter(|_| self.strict);
        let proven = named
            .filter(|_| exact && !through_value && !is_retaining)
            .filter(|_| args.iter().all(|a| a.name.is_none()))
            .and_then(|k| self.proofs.imported.get(k))
            .filter(|reads| reads.len() == args.len());
        let refuted = named.and_then(|k| self.proofs.refuted.get(k));

        for (i, a) in args.iter().enumerate() {
            let mut t = self.taint_of(&a.value);
            if proven.is_some_and(|reads| reads[i]) {
                continue;
            }
            let reaches = through_value
                || known.is_some_and(|info| {
                    info.param_reaches_value.get(i + offset) == Some(&true)
                });
            if reaches {
                // A function value keeps what it likes without a reference,
                // and `.to()` may hand it the receiver itself, so the
                // receiver must not be released either.
                let receivers = self.cast_receivers(&a.value);
                t.extend(receivers);
                self.reaches_value.extend(t.iter().copied());
                self.escape_all(&t);
            }
            if t.is_empty() {
                continue;
            }
            let captive = !is_retaining
                && arity_ok
                && !refuted.is_some_and(|reads| reads.get(i) != Some(&true))
                && known.is_some_and(|info| {
                    info.param_escapes
                        .get(i + offset)
                        .is_some_and(|esc| !esc)
                });
            if !captive {
                self.escape_all(&t);
            }
        }

        if is_retaining {
            self.escape_all(&recv_taint);
            return Taint::new();
        }

        // Result taint.
        if let Some(m) = &method_name {
            // `.to()` to what the receiver already is hands it back.
            if ALIAS_PRESERVING_METHODS.contains(&m.as_str()) || (self.strict && m == "to") {
                return recv_taint;
            }
            // An unknown method on an aliasing receiver: the receiver is only
            // read (it is `self`, which the callee owns), and the result is a
            // fresh value unless the method is alias-preserving.
            return Taint::new();
        }
        Taint::new()
    }

    /// Whether `e` is the builtin `range` of bounds that only read what they
    /// name, or such a range expression.
    fn is_read_only_range(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Paren(inner) => self.is_read_only_range(inner),
            ExprKind::Range { start, end, .. } => {
                [start, end].into_iter().flatten().all(|bound| self.only_reads(bound))
            }
            ExprKind::Call { callee, args } => {
                self.calls_builtin(callee, "range")
                    && args.iter().all(|a| self.only_reads(&a.value))
            }
            _ => false,
        }
    }

    /// Whether evaluating `e` can keep nothing it names: it runs no code of
    /// the program's.
    fn only_reads(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::IntLiteral(_) | ExprKind::Ident(_) => true,
            ExprKind::Paren(inner)
            | ExprKind::UnaryOp { operand: inner, .. }
            | ExprKind::MemberAccess { object: inner, .. } => self.only_reads(inner),
            ExprKind::BinaryOp { left, right, .. } => {
                self.only_reads(left) && self.only_reads(right)
            }
            ExprKind::Subscript { object, index } => {
                matches!(index.as_ref(), SubscriptKind::Index(i) if self.only_reads(i))
                    && self.only_reads(object)
            }
            ExprKind::Call { callee, args } => {
                self.calls_builtin(callee, "len") && args.iter().all(|a| self.only_reads(&a.value))
            }
            _ => false,
        }
    }

    /// Whether `callee` is certain to call the builtin `name`.
    fn calls_builtin(&self, callee: &Expr, name: &str) -> bool {
        matches!(&callee.kind, ExprKind::Ident(sym)
            if (self.resolve)(*sym) == name
                && !self.hides_builtin(*sym)
                && !self.nested_fns.contains(sym)
                && self.builtin_named(name).is_none()
                && self.modules.resolve_call(self.defs, self.key, name) == (None, true))
    }

    /// What a comprehension's iterable or element puts into its list.
    fn taint_of_comprehended(&mut self, e: &Expr) -> Taint {
        if !self.strict {
            return self.mentioned_params_expr(e);
        }
        let mut t = self.taint_of(e);
        t.extend(self.taint_of_mentions(e, false));
        t
    }

    /// The parameters `e` mentions by their own names, in the places the rules
    /// for temporaries look.
    fn mentioned_params_expr(&self, e: &Expr) -> Taint {
        let mut out = Taint::new();
        collect_expr_idents(e, &mut |sym| {
            if let Some(&i) = self.params.get(&sym) {
                out.insert(i);
            }
        });
        out
    }

    /// The parameters behind every name `e` mentions, at any depth: what a
    /// lambda captures (`captured`), or what a comprehension may put into its
    /// list. An index or a condition there is only read, and the list is given
    /// neither; what a call in one keeps is found by the walk of each part.
    fn taint_of_mentions(&self, e: &Expr, captured: bool) -> Taint {
        let mut mentions = Mentions {
            captured,
            ..Mentions::default()
        };
        mentions.visit_expr(e);
        if mentions.opaque {
            return self.params.values().copied().collect();
        }
        let mut out = Taint::new();
        for sym in mentions.names {
            out.extend(self.taint_of_name(sym));
        }
        if mentions.self_ref {
            out.extend(self.taint_of_self());
        }
        out
    }
}

fn collect_block_idents(b: &Block, f: &mut impl FnMut(Symbol)) {
    for s in &b.stmts {
        collect_stmt_idents(s, f);
    }
}

fn collect_stmt_idents(s: &Stmt, f: &mut impl FnMut(Symbol)) {
    match &s.kind {
        StmtKind::VarDecl {
            value: Some(v), ..
        } => collect_expr_idents(v, f),
        StmtKind::Assign { target, value, .. } => {
            collect_expr_idents(target, f);
            collect_expr_idents(value, f);
        }
        StmtKind::Return(Some(e)) | StmtKind::Expr(e) => {
            collect_expr_idents(e, f)
        }
        StmtKind::If {
            condition,
            then_block,
            elif_clauses,
            else_block,
        } => {
            collect_expr_idents(condition, f);
            collect_block_idents(then_block, f);
            for (c, b) in elif_clauses {
                collect_expr_idents(c, f);
                collect_block_idents(b, f);
            }
            if let Some(b) = else_block {
                collect_block_idents(b, f);
            }
        }
        StmtKind::For { iterable, body, .. } => {
            collect_expr_idents(iterable, f);
            collect_block_idents(body, f);
        }
        StmtKind::While { condition, body } => {
            collect_expr_idents(condition, f);
            collect_block_idents(body, f);
        }
        StmtKind::WhileLet { expr, body, .. } => {
            collect_expr_idents(expr, f);
            collect_block_idents(body, f);
        }
        StmtKind::Match { subject, arms } => {
            collect_expr_idents(subject, f);
            for a in arms {
                if let Some(g) = &a.guard {
                    collect_expr_idents(g, f);
                }
                collect_block_idents(&a.body, f);
            }
        }
        StmtKind::Decorated { stmt, .. } => collect_stmt_idents(stmt, f),
        _ => {}
    }
}

fn collect_expr_idents(e: &Expr, f: &mut impl FnMut(Symbol)) {
    match &e.kind {
        ExprKind::Ident(sym) => f(*sym),
        ExprKind::Paren(i) | ExprKind::UnaryOp { operand: i, .. } => {
            collect_expr_idents(i, f)
        }
        ExprKind::MemberAccess { object, .. } => collect_expr_idents(object, f),
        ExprKind::Subscript { object, .. } => collect_expr_idents(object, f),
        ExprKind::BinaryOp { left, right, .. } | ExprKind::Pipe { left, right } => {
            collect_expr_idents(left, f);
            collect_expr_idents(right, f);
        }
        ExprKind::Call { callee, args } => {
            collect_expr_idents(callee, f);
            for a in args {
                collect_expr_idents(&a.value, f);
            }
        }
        ExprKind::ListLiteral(xs) | ExprKind::TupleLiteral(xs) => {
            for x in xs {
                collect_expr_idents(x, f);
            }
        }
        ExprKind::DictLiteral(ps) => {
            for (k, v) in ps {
                collect_expr_idents(k, f);
                collect_expr_idents(v, f);
            }
        }
        ExprKind::Lambda { body, .. } => collect_expr_idents(body, f),
        ExprKind::BlockExpr(b) => collect_block_idents(b, f),
        ExprKind::IfExpr {
            condition,
            then_expr,
            else_expr,
        } => {
            collect_expr_idents(condition, f);
            collect_expr_idents(then_expr, f);
            collect_expr_idents(else_expr, f);
        }
        ExprKind::ListComp {
            element,
            generators,
        } => {
            collect_expr_idents(element, f);
            for g in generators {
                collect_expr_idents(&g.iterable, f);
            }
        }
        ExprKind::Range { start, end, .. } => {
            for x in [start, end].into_iter().flatten() {
                collect_expr_idents(x, f);
            }
        }
        ExprKind::FString(parts) => {
            for p in parts {
                if let nsl_ast::expr::FStringPart::Expr(ex) = p {
                    collect_expr_idents(ex, f);
                }
            }
        }
        _ => {}
    }
}

/// The names an expression mentions; see [`Walker::taint_of_mentions`].
#[derive(Default)]
struct Mentions {
    names: HashSet<Symbol>,
    self_ref: bool,
    /// A closure keeps every name it mentions, an index or a condition too.
    captured: bool,
    /// It holds a block the visitor does not look into.
    opaque: bool,
}

impl Visitor for Mentions {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        self.opaque |= matches!(stmt.kind, StmtKind::QuantBlock(_) | StmtKind::ServeBlock(_));
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Ident(sym) => {
                self.names.insert(*sym);
            }
            ExprKind::SelfRef => self.self_ref = true,
            ExprKind::Subscript { object, .. } if !self.captured => self.visit_expr(object),
            ExprKind::ListComp {
                element,
                generators,
            } if !self.captured => {
                self.visit_expr(element);
                for g in generators {
                    self.visit_expr(&g.iterable);
                }
            }
            ExprKind::Lambda { body, .. } => {
                let outer = std::mem::replace(&mut self.captured, true);
                self.visit_expr(body);
                self.captured = outer;
            }
            _ => walk_expr(self, expr),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsl_ast::stmt::StmtKind;
    use nsl_lexer::Interner;

    /// Parse `src` and collect every top-level fn and model method into the
    /// keying scheme `analyze` expects, then run the analysis.
    fn analyze_src(src: &str) -> EscapeAnalysis {
        let mut interner = Interner::new();
        let defs = parse_defs(src, &mut interner);
        let resolve = |sym: Symbol| {
            interner.resolve(sym.0).unwrap_or("<unknown>").to_string()
        };
        EscapeAnalysis::analyze(&defs, &resolve)
    }

    /// `main` compiled with the imported modules `deps`, keyed as
    /// `build_escape_analysis` keys them.
    fn analyze_with_imports(main: &str, deps: &[(&str, &str)]) -> EscapeAnalysis {
        analyze_declaring(main, deps, &[])
    }

    /// [`analyze_with_imports`] in a program that also declares `declared`
    /// without the analysis having their bodies.
    fn analyze_declaring(main: &str, deps: &[(&str, &str)], declared: &[&str]) -> EscapeAnalysis {
        let mut interner = Interner::new();
        let mut defs = parse_defs(main, &mut interner);
        let mut modules = Modules {
            declared: declared.iter().map(|n| n.to_string()).collect(),
            ..Modules::default()
        };
        for (module, src) in deps {
            for (name, def) in parse_defs(src, &mut interner) {
                let key = imported_key(module, &name);
                modules
                    .declares
                    .entry(module.to_string())
                    .or_default()
                    .insert(name.clone(), key.clone());
                modules.module_of.insert(key.clone(), module.to_string());
                modules
                    .imported
                    .entry(name)
                    .and_modify(|k| *k = None)
                    .or_insert(Some(key.clone()));
                defs.insert(key, def);
            }
        }
        let resolve = |sym: Symbol| {
            interner.resolve(sym.0).unwrap_or("<unknown>").to_string()
        };
        EscapeAnalysis::analyze_in_modules(&defs, &modules, &resolve)
    }

    fn parse_defs(src: &str, interner: &mut Interner) -> HashMap<String, FnDef> {
        let (tokens, lex_diags) = nsl_lexer::tokenize(src, nsl_errors::FileId(0), interner);
        assert!(
            !lex_diags
                .iter()
                .any(|d| matches!(d.level, nsl_errors::Level::Error)),
            "lex errors: {lex_diags:?}"
        );
        let parsed = nsl_parser::parse(&tokens, interner);
        assert!(
            !parsed
                .diagnostics
                .iter()
                .any(|d| matches!(d.level, nsl_errors::Level::Error)),
            "parse errors: {:?}",
            parsed.diagnostics
        );

        let mut defs: HashMap<String, FnDef> = HashMap::new();
        for s in &parsed.module.stmts {
            match &s.kind {
                StmtKind::FnDef(f) => {
                    let name = interner.resolve(f.name.0).unwrap().to_string();
                    defs.insert(name, f.clone());
                }
                StmtKind::ModelDef(md) => {
                    let model = interner.resolve(md.name.0).unwrap().to_string();
                    for m in &md.members {
                        if let nsl_ast::decl::ModelMember::Method(f, _) = m {
                            let meth = interner.resolve(f.name.0).unwrap().to_string();
                            defs.insert(method_key(&model, &meth), f.clone());
                        }
                    }
                }
                _ => {}
            }
        }
        defs
    }

    #[test]
    fn a_builtin_that_reads_its_argument_does_not_keep_it() {
        let a = analyze_src(
            "fn l(p: Tensor) -> Tensor:\n    return mean(p)\nfn show(p: Tensor):\n    print(p)\n",
        );
        assert!(a.param_is_captive("l", 0));
        assert!(a.param_is_captive("show", 0));
    }

    #[test]
    fn map_and_filter_call_their_function_and_drop_it() {
        for builtin in ["map", "filter"] {
            let a = analyze_src(&format!("fn f(g, xs):\n    return {builtin}(g, xs)\n"));
            assert!(a.param_is_captive("f", 0), "{builtin}");
            // The list's elements can end up in the result.
            assert!(!a.param_is_captive("f", 1), "{builtin}");
        }
        // A function of the program's own that is called `map` may keep it.
        let a = analyze_src(
            "fn map(g, xs):\n    return [g]\nfn f(g, xs):\n    return map(g, xs)\n",
        );
        assert!(!a.param_is_captive("f", 0));
    }

    /// `src`, where every method call's receiver is `receiver` and the
    /// program declares the fields `fields`.
    fn analyze_receiving(src: &str, receiver: Receiver, fields: &[&str]) -> EscapeAnalysis {
        let mut interner = Interner::new();
        let defs = parse_defs(src, &mut interner);
        let modules = Modules {
            fields: fields.iter().map(|f| f.to_string()).collect(),
            ..Modules::default()
        };
        let resolve = |sym: Symbol| {
            interner.resolve(sym.0).unwrap_or("<unknown>").to_string()
        };
        EscapeAnalysis::analyze_typed(&defs, &modules, &|_| receiver.clone(), &resolve)
    }

    /// One model has a method `step` that keeps nothing.
    const ONE_STEP: &str = "model Other:\n    fn step(self, x: Tensor) -> Tensor:\n        return x * 2.0\nfn go(h, p: Tensor) -> Tensor:\n    return h.step(p)\n";

    #[test]
    fn only_that_model_runs_the_method_of_that_name() {
        let own = Receiver::Model("Other".to_string());
        assert!(analyze_receiving(ONE_STEP, own, &[]).param_is_captive("go", 1));
        let other = Receiver::Model("Another".to_string());
        for receiver in [other, Receiver::Struct, Receiver::Other] {
            let a = analyze_receiving(ONE_STEP, receiver.clone(), &[]);
            assert!(!a.param_is_captive("go", 1), "{receiver:?}");
        }
    }

    #[test]
    fn a_known_model_runs_its_own_method_of_a_shared_name() {
        let src = "model Reads:\n    fn step(self, x: Tensor) -> Tensor:\n        return x * 2.0\nmodel Keeps:\n    fn step(self, x: Tensor) -> int:\n        self.held = x\n        return 0\nfn go(h, p: Tensor):\n    h.step(p)\nmodel Own:\n    fn step(self, x: Tensor) -> Tensor:\n        return x * 2.0\n    fn run(self, p: Tensor):\n        self.step(p)\n";
        let on = |model: &str| {
            analyze_receiving(src, Receiver::Model(model.to_string()), &[])
                .param_only_reads("go", 1)
        };
        assert!(on("Reads"));
        assert!(!on("Keeps"));
        // A model without the method does not run another's.
        assert!(!on("Another"));
        // Untyped, the name says nothing; `self` is its own model.
        let a = analyze_receiving(src, Receiver::Unknown, &[]);
        assert!(!a.param_only_reads("go", 1));
        assert!(a.param_only_reads("Own::run", 0));
    }

    /// Two models declare `step`, so the looser rules resolve neither.
    #[test]
    fn a_temporary_is_released_where_either_verdict_proves_it() {
        let src = "model Reads:\n    fn step(self, x: Tensor) -> Tensor:\n        return x * 2.0\nmodel Keeps:\n    fn step(self, x: Tensor) -> int:\n        self.held = x\n        return 0\nfn go(h, p: Tensor):\n    h.step(p)\n";
        let on = |src: &str, model: &str| {
            analyze_receiving(src, Receiver::Model(model.to_string()), &[])
        };
        let reads = on(src, "Reads");
        assert!(!reads.param_is_captive("go", 1), "the looser rules are unchanged");
        assert!(reads.temporary_is_captive("go", 1));
        assert!(!reads.temporary_is_captive("not_a_function", 0));
        assert!(!on(src, "Keeps").temporary_is_captive("go", 1));
        // A function named like a builtin in some body: the stricter rules
        // add nothing.
        let nested = format!(
            "{src}fn other(t: Tensor):\n    fn exp(y: Tensor) -> Tensor:\n        return y\n    exp(t)\n"
        );
        assert!(!on(&nested, "Reads").temporary_is_captive("go", 1));
    }

    #[test]
    fn a_field_of_a_methods_name_may_be_what_is_called() {
        let a = analyze_receiving(ONE_STEP, Receiver::Unknown, &[]);
        assert!(a.param_is_captive("go", 1));
        for receiver in [Receiver::Unknown, Receiver::Struct] {
            let a = analyze_receiving(ONE_STEP, receiver.clone(), &["step"]);
            assert!(!a.param_is_captive("go", 1), "{receiver:?}");
            // The function held there may keep it without a reference.
            assert!(a.param_reaches_value("go", 1), "{receiver:?}");
        }
        // A model that has the method runs it, whatever else has the field.
        let own = Receiver::Model("Other".to_string());
        assert!(analyze_receiving(ONE_STEP, own, &["step"]).param_is_captive("go", 1));
    }

    #[test]
    fn self_in_an_imported_body_is_its_own_model() {
        let src = "model A:\n    fn keep(self, x: Tensor):\n        let y = x * 2.0\n    fn go(self, p: Tensor):\n        self.keep(p)\n";
        let a = analyze_receiving(src, Receiver::Unknown, &["keep"]);
        assert!(a.param_is_captive("A::go", 0));
    }

    #[test]
    fn a_builtin_that_can_hand_its_argument_back_keeps_the_alias() {
        for body in ["contiguous(p)", "unsqueeze(p, 0)", "str(p)", "int(p)"] {
            let a = analyze_src(&format!("fn f(p: Tensor) -> Tensor:\n    return {body}\n"));
            assert!(!a.param_is_captive("f", 0), "{body}");
        }
    }

    #[test]
    fn a_name_that_is_not_that_builtin_still_keeps_its_argument() {
        // A parameter, a loop variable and a user function named like one.
        let a = analyze_src("fn f(mean, p: Tensor):\n    let r = mean(p)\n");
        assert!(!a.param_is_captive("f", 1));
        let a = analyze_src("fn f(fns, p: Tensor):\n    for mean in fns:\n        mean(p)\n");
        assert!(!a.param_is_captive("f", 1));
        let a = analyze_src(
            "fn mean(t: Tensor) -> Tensor:\n    return t\nfn f(p: Tensor) -> Tensor:\n    return mean(p)\n",
        );
        assert!(!a.param_is_captive("f", 0));
    }

    #[test]
    fn an_imported_function_is_judged_by_its_body() {
        let a = analyze_with_imports(
            "fn step(p: Tensor, y: Tensor) -> Tensor:\n    return loss(p, y)\n",
            &[(
                "lib",
                "fn loss(p: Tensor, y: Tensor) -> Tensor:\n    return mean(diff(p, y))\nfn diff(a: Tensor, b: Tensor) -> Tensor:\n    return a - b\nfn same(t: Tensor) -> Tensor:\n    return t\n",
            )],
        );
        assert!(a.param_is_captive("loss", 0));
        assert!(a.param_is_captive("loss", 1));
        assert!(a.param_is_captive("step", 0));
        assert!(!a.param_is_captive("same", 0));
    }

    #[test]
    fn a_name_two_imported_modules_declare_keeps_its_arguments() {
        let a = analyze_with_imports(
            "fn f(p: Tensor):\n    g(p)\n",
            &[
                ("a", "fn g(t: Tensor):\n    print(t)\n"),
                ("b", "fn g(t: Tensor):\n    print(t)\n"),
            ],
        );
        assert!(!a.param_is_captive("g", 0));
        assert!(!a.param_is_captive("f", 0));
    }

    #[test]
    fn a_declared_name_is_not_the_builtin_of_that_name() {
        // A struct or model constructor keeps its arguments, and so may a
        // function this compile only knows by name.
        let src = "fn keep(p: Tensor) -> Tensor:\n    return mean(p)\n";
        assert!(analyze_src(src).param_is_captive("keep", 0));
        assert!(!analyze_declaring(src, &[], &["mean"]).param_is_captive("keep", 0));
        // Written inside an imported module too.
        let a = analyze_declaring("", &[("lib", src)], &["mean"]);
        assert!(!a.param_is_captive("keep", 0));
    }

    #[test]
    fn a_call_inside_an_imported_module_reaches_its_own_function() {
        // `lib`'s `keep` returns its argument; the module being compiled has
        // an unrelated `keep` that only reads it.
        let a = analyze_with_imports(
            "fn keep(t: Tensor):\n    print(t)\n",
            &[(
                "lib",
                "fn keep(t: Tensor) -> Tensor:\n    return t\nfn use(t: Tensor) -> Tensor:\n    return keep(t)\n",
            )],
        );
        assert!(a.param_is_captive("keep", 0));
        assert!(!a.param_is_captive("use", 0));
    }

    /// The load-bearing indexing fact: the parser materialises `self` as an
    /// ordinary `Param`, so `param_escapes[0]` describes the RECEIVER, not the
    /// first argument. Call sites pass argument indices. Getting this wrong
    /// silently consults the neighbouring parameter's flag — which is how the
    /// first wiring of this pass looked correct on a fixture where `self`
    /// happened not to escape.
    #[test]
    fn method_arg_indices_skip_the_self_param() {
        let a = analyze_src(
            "model M:\n    buf: Tensor = zeros([2])\n\n    fn stash(self, t: Tensor) -> Tensor:\n        self.buf = t\n        return t\n",
        );
        // `t` is BOTH stored into a field and returned — it must escape, and
        // the query must reach it through arg index 0, not param index 0.
        assert!(
            !a.param_is_captive("M::stash", 0),
            "arg 0 of M::stash escapes (stored into self.buf) but was reported captive \
             — the self-offset is wrong"
        );
    }

    #[test]
    fn read_only_method_param_is_captive() {
        let a = analyze_src(
            "model M:\n    w: Tensor = zeros([2])\n\n    fn forward(self, x: Tensor) -> Tensor:\n        return silu(x @ self.w)\n",
        );
        assert!(
            a.param_is_captive("M::forward", 0),
            "x is only read, so it must be captive"
        );
    }

    #[test]
    fn returned_param_escapes() {
        let a = analyze_src("fn ident(t: Tensor) -> Tensor:\n    return t\n");
        assert!(!a.param_is_captive("ident", 0));
    }

    #[test]
    fn param_returned_through_a_view_escapes() {
        let a = analyze_src(
            "fn v(t: Tensor) -> Tensor:\n    let r = t.reshape([4, 4])\n    return r\n",
        );
        assert!(
            !a.param_is_captive("v", 0),
            "reshape is alias-preserving, so returning the view escapes t"
        );
    }

    #[test]
    fn param_returned_through_a_cast_is_captive() {
        // `.to()` counts a reference even when it hands the receiver back, so
        // the argument may be released after the call.
        for body in ["t.to(f64)", "t.to(cpu)"] {
            let a = analyze_src(&format!("fn f(t: Tensor) -> Tensor:\n    return {body}\n"));
            assert!(a.param_is_captive("f", 0), "{body}");
        }
    }

    #[test]
    fn param_returned_through_a_fresh_op_is_captive() {
        let a = analyze_src("fn f(t: Tensor) -> Tensor:\n    let r = t * 2.0\n    return r\n");
        assert!(
            a.param_is_captive("f", 0),
            "a binary op produces a fresh result, so t itself does not escape"
        );
    }

    #[test]
    fn param_in_aggregate_escapes() {
        let a = analyze_src("fn f(t: Tensor) -> int:\n    let xs = [t]\n    return 1\n");
        assert!(!a.param_is_captive("f", 0));
    }

    #[test]
    fn escape_propagates_through_a_callee() {
        let a = analyze_src(
            "fn sink(t: Tensor) -> Tensor:\n    return t\n\nfn outer(u: Tensor) -> Tensor:\n    return sink(u)\n",
        );
        assert!(!a.param_is_captive("sink", 0));
        assert!(
            !a.param_is_captive("outer", 0),
            "u reaches sink, whose param escapes, so u escapes too"
        );
    }

    #[test]
    fn read_only_callee_keeps_caller_param_captive() {
        let a = analyze_src(
            "fn pure(t: Tensor) -> Tensor:\n    return t * 2.0\n\nfn outer(u: Tensor) -> Tensor:\n    return pure(u)\n",
        );
        assert!(a.param_is_captive("pure", 0));
        assert!(a.param_is_captive("outer", 0));
    }

    #[test]
    fn unknown_callee_is_never_captive() {
        let a = analyze_src("fn f(t: Tensor) -> Tensor:\n    return t * 2.0\n");
        assert!(!a.param_is_captive("not_a_function", 0));
        assert!(!a.param_is_captive("f", 7), "out-of-range index");
    }

    // ── Regression tests for the four missed-escape paths found in adversarial
    // review (2026-07-24). Each was a genuine USE-AFTER-FREE: the parameter was
    // reported captive, so the caller freed a fresh argument that the callee
    // had stored into a field. Field stores take no retain.

    /// S1: `if`/`else` were walked in sequence against one shared alias map
    /// with a STRONG update, so the branch walked LAST clobbered the other.
    #[test]
    fn branch_join_does_not_clobber_the_other_arm() {
        let a = analyze_src(
            "model C:\n    buf: Tensor = zeros([4])\n\n    fn put(self, t: Tensor, flag: bool) -> int:\n        let v = t\n        if flag:\n            v = t\n        else:\n            v = t * 2.0\n        self.buf = v\n        return 0\n",
        );
        assert!(
            !a.param_is_captive("C::put", 0),
            "t reaches self.buf through the THEN arm; the else arm's fresh \
             value must not erase that (strong-update clobber is back)"
        );
    }

    /// S4 (branch-join twin, else-arm form): the arm that hands the parameter
    /// straight back is walked LAST here, the mirror of the then-arm case, so
    /// the two together pin the join in both directions.
    #[test]
    fn branch_join_catches_the_else_arm_too() {
        let a = analyze_src(
            "model C:\n    buf: Tensor = zeros([4])\n\n    fn pick(self, t: Tensor, flag: bool) -> int:\n        let v = zeros([4])\n        if flag:\n            v = zeros([4])\n        else:\n            v = t\n        self.buf = v\n        return 0\n",
        );
        assert!(
            !a.param_is_captive("C::pick", 0),
            "the else arm binds v to the parameter itself"
        );
    }

    /// S3: a store can textually PRECEDE the assignment that makes the stored
    /// symbol alias a parameter. The old fixed two-pass walk could not see it,
    /// because pass 2 re-executed the `let` and wiped what pass 1 learned.
    #[test]
    fn loop_carried_alias_reaches_an_earlier_store() {
        let a = analyze_src(
            "model P:\n    last: Tensor = zeros([4])\n\n    fn run(self, x: Tensor, n: int) -> int:\n        let cur = zeros([4])\n        for i in range(n):\n            self.last = cur\n            cur = x\n        return 0\n",
        );
        assert!(
            !a.param_is_captive("P::run", 0),
            "from iteration 2 onward self.last IS x — the intra-body fixpoint \
             must reach the store that precedes the aliasing assignment"
        );
    }

    /// S2: `x |> f(a)` lowers to `f(x, a)`. Treating it as a binary op threw
    /// away the piped value's taint and never consulted f's escape facts.
    #[test]
    fn pipe_is_treated_as_a_call() {
        let a = analyze_src(
            "model C:\n    buf: Tensor = zeros([4])\n\nfn keep(t: Tensor, c: C) -> int:\n    c.buf = t\n    return 0\n\nfn outer(u: Tensor, c: C) -> int:\n    return u |> keep(c)\n",
        );
        assert!(!a.param_is_captive("keep", 0), "keep stores t into a field");
        assert!(
            !a.param_is_captive("outer", 0),
            "u is piped into keep's escaping parameter 0"
        );
    }

    /// S5: `grad`/`train` block bodies are compiled against the ENCLOSING
    /// state, so they see enclosing parameters. The statement catch-all used to
    /// skip them outright.
    #[test]
    fn block_statement_bodies_are_not_invisible() {
        let a = analyze_src(
            "model C:\n    buf: Tensor = zeros([4])\n\n    fn go(self, t: Tensor) -> int:\n        grad(t):\n            self.buf = t\n        return 0\n",
        );
        assert!(
            !a.param_is_captive("C::go", 0),
            "the store inside the grad block must not be invisible"
        );
    }

    /// S8: the parser accepts `self` as a parameter name in ANY list. Only a
    /// model method actually has a receiver, so a free function must not get
    /// the argument-index offset.
    #[test]
    fn free_function_named_self_param_gets_no_offset() {
        let a = analyze_src(
            "model C:\n    buf: Tensor = zeros([4])\n\nfn f(self: Tensor, t: Tensor, c: C) -> int:\n    c.buf = self\n    return 0\n",
        );
        assert!(
            !a.param_is_captive("f", 0),
            "argument 0 of a FREE function is its first declared parameter, \
             even when that parameter is spelled `self` — it is stored into a \
             field here, so it escapes"
        );
    }

    // Each of these let a caller release a list element the callee still
    // held: a part of the body was never walked.

    const KEEP: &str = "fn add(into, p) -> int:\n    into.append(p)\n    return 0\n";

    #[test]
    fn a_lambda_captures_what_it_names_anywhere() {
        for body in [
            "    let q = p\n    return || total(q)\n",
            "    let k = [0.0]\n    return || k[which(p)]\n",
            "    return || len([1 for i in range(3) if i < sum(p).item()])\n",
        ] {
            let a = analyze_src(&format!("fn f(p):\n{body}"));
            assert!(!a.param_only_reads("f", 0), "{body}");
        }
    }

    #[test]
    fn a_comprehension_is_walked_through() {
        for body in [
            "    return len([1 for i in range(1) if add(into, p) > 0])\n",
            "    let q = p\n    return len([add(into, q) for i in range(1)])\n",
            "    let q = p\n    return len([q for i in range(1)])\n",
        ] {
            let a = analyze_src(&format!("{KEEP}fn f(into, p):\n{body}"));
            assert!(!a.param_only_reads("f", 1), "{body}");
        }
        // A condition that only reads keeps nothing.
        let a = analyze_src("fn f(p):\n    return len([i for i in range(9) if i < sum(p).item()])\n");
        assert!(a.param_only_reads("f", 0));
    }

    #[test]
    fn a_call_in_a_target_or_a_callee_is_walked() {
        for body in [
            "    let t = [0.0]\n    t[add(into, p)] = 1.0\n",
            "    let t = [0.0]\n    t[add(into, p)] += 1.0\n",
            "    let fs = [len]\n    return fs[add(into, p)](into)\n",
            "    return pick(into, p)(1)\n",
        ] {
            let a = analyze_src(&format!(
                "{KEEP}fn pick(into, p):\n    into.append(p)\n    return len\nfn f(into, p):\n{body}"
            ));
            assert!(!a.param_only_reads("f", 1), "{body}");
        }
    }

    #[test]
    fn a_reassigned_parameter_holds_the_other_one() {
        let a = analyze_src("fn f(into, a, b):\n    a = b\n    into.append(a)\n");
        assert!(!a.param_only_reads("f", 1));
        assert!(!a.param_only_reads("f", 2), "b is stored under the name a");
    }

    /// What only picks an element out, or filters one, is not put into the
    /// list: counting it kept a temporary passed for it, which then leaked.
    #[test]
    fn a_comprehension_is_not_given_an_index_or_a_condition() {
        for body in [
            "    return len([table[p.shape[0] - 1] for i in range(1)])\n",
            "    return len([i for i in table[p.shape[0]:]])\n",
            "    return len([table[0][len(table[p.shape[0]])] for i in range(1)])\n",
            "    return len([[1 for j in range(2) if j < sum(p).item()] for i in range(1)])\n",
        ] {
            let a = analyze_src(&format!("fn f(table, p):\n{body}"));
            assert!(a.param_only_reads("f", 1), "{body}");
        }
        // A closure there keeps what it names, and a call what it stores.
        for body in [
            "    return len([|| table[p.shape[0]] for i in range(1)])\n",
            "    return len([table[add(table, p)] for i in range(1)])\n",
        ] {
            let a = analyze_src(&format!("{KEEP}fn f(table, p):\n{body}"));
            assert!(!a.param_only_reads("f", 1), "{body}");
        }
    }

    /// Each pass carries an alias one assignment further, so the walk must go
    /// on until nothing changes.
    #[test]
    fn a_long_chain_of_assignments_is_followed_to_its_end() {
        let n = 24;
        let mut src = "fn f(into, z, p):\n".to_string();
        for i in 1..=n {
            src += &format!("    let a{i} = z\n");
        }
        src += &format!("    for i in range(30):\n        into.append(a{n})\n");
        for i in (2..=n).rev() {
            src += &format!("        a{i} = a{}\n", i - 1);
        }
        src += "        a1 = p\n";
        let a = analyze_src(&src);
        assert!(!a.param_only_reads("f", 2));
    }

    /// A chain that runs against the source took one pass per link.
    #[test]
    fn a_long_reversed_chain_of_assignments_is_followed_to_its_end() {
        let n = 3000;
        let mut src = "fn f(into, z, p):\n".to_string();
        for i in 1..=n {
            src += &format!("    let a{i} = z\n");
        }
        src += &format!("    for i in range(30):\n        into.append(a{n})\n");
        for i in (2..=n).rev() {
            src += &format!("        a{i} = a{}\n", i - 1);
        }
        src += "        a1 = p\n";
        for i in (1..n).rev() {
            src += &format!("        a{} = a{i}\n", i + 1);
        }
        let a = analyze_src(&src);
        assert!(!a.param_only_reads("f", 2));
    }

    #[test]
    fn a_nested_function_named_like_a_builtin_is_not_that_builtin() {
        for name in ["mean", "map", "len", "print", "stack"] {
            let a = analyze_src(&format!(
                "fn f(into, p):\n    fn {name}(h, x):\n        h.append(x)\n    {name}(into, p)\n"
            ));
            assert!(!a.param_only_reads("f", 1), "{name}");
        }
    }

    #[test]
    fn a_module_function_is_not_the_method_of_its_name() {
        // `lib.step` keeps its argument; the model's `step` only reads.
        let reader = "model R:\n    fn step(self, h, x: Tensor) -> Tensor:\n        return x * 2.0\n";
        let relay = "fn relay(h, p):\n    l.step(h, p)\nfn deep(h, p):\n    l.sub.step(h, p)\n";
        let a = analyze_receiving(&format!("{reader}{relay}"), Receiver::Unknown, &[]);
        assert!(!a.param_only_reads("relay", 1));
        assert!(!a.param_only_reads("deep", 1));
        // A value of the body is still taken for the one method of the name.
        for body in ["    h.step(h, p)\n", "    for m in h:\n        m.step(h, p)\n"] {
            let a = analyze_receiving(&format!("{reader}fn f(h, p):\n{body}"), Receiver::Unknown, &[]);
            assert!(a.param_only_reads("f", 1), "{body}");
        }
    }

    #[test]
    fn a_piped_list_holds_what_is_put_in_it_and_is_walked_once() {
        let a = analyze_src("fn f(p):\n    return [p] |> len\n");
        assert!(!a.param_is_captive("f", 0));
        // Walking each list twice took 2^40 walks.
        let mut body = "p".to_string();
        for _ in 0..40 {
            body = format!("[{body}] |> g");
        }
        let a = analyze_src(&format!("fn f(p):\n    return {body}\n"));
        assert!(!a.param_is_captive("f", 0));
    }

    /// A temporary is released by the rules it always was; only a list slot
    /// asks the stricter ones, whose extra findings would leak temporaries.
    #[test]
    fn the_stricter_rules_are_for_list_slots_only() {
        // `y` may alias `p`, and the comprehension names `y`.
        let a = analyze_src(
            "fn f(p):\n    let y = p.reshape([2, 2])\n    return len([sum(y[i]) for i in range(2)])\n",
        );
        assert!(a.param_is_captive("f", 0));
        assert!(!a.param_only_reads("f", 0));
        // A method of the name in an imported decorated model.
        let src = "fn f(m, p):\n    return m.step(p)\nmodel One:\n    fn step(self, x: Tensor) -> Tensor:\n        return x * 2.0\n";
        let mut interner = Interner::new();
        let defs = parse_defs(src, &mut interner);
        let modules = Modules {
            decorated_methods: ["step".to_string()].into_iter().collect(),
            ..Modules::default()
        };
        let resolve = |sym: Symbol| {
            interner.resolve(sym.0).unwrap_or("<unknown>").to_string()
        };
        let a = EscapeAnalysis::analyze_in_modules(&defs, &modules, &resolve);
        assert!(a.param_is_captive("f", 1));
        assert!(!a.param_only_reads("f", 1));
    }

    /// `p.to(f32)` of an f32 tensor and `p.T` of a vector are `p`.
    #[test]
    fn a_result_that_can_be_the_argument_itself_keeps_its_slot() {
        for value in ["p.to(f32)", "p.T", "half_to_f32(p)", "cast_like(p, p)"] {
            let a = analyze_src(&format!("fn f(into, p):\n    into.append({value})\n"));
            assert!(!a.param_only_reads("f", 1), "{value}");
            let a = analyze_src(&format!("fn f(p):\n    let q = {value}\n    return q\n"));
            assert!(!a.param_only_reads("f", 0), "{value}");
        }
    }

    #[test]
    fn a_range_that_only_reads_its_bounds_keeps_nothing() {
        for range in [
            "range(x.shape[0])",
            "range(0, x.shape[0] - 1, 2)",
            "(range((len(x) + 1) // 2))",
            "0..x.shape[0]",
        ] {
            let a = analyze_src(&format!("fn f(x):\n    return [i for i in {range}]\n"));
            assert!(a.param_is_captive("f", 0), "{range}");
            assert!(a.param_only_reads("f", 0), "{range}");
        }
        // The list itself, and an element, are what the list is given.
        for body in ["[x for _ in range(3)]", "[y for y in x]"] {
            let a = analyze_src(&format!("fn f(x):\n    return {body}\n"));
            assert!(!a.param_is_captive("f", 0), "{body}");
        }
    }

    /// A bound that calls anything else is judged by what it names, as before.
    #[test]
    fn a_range_that_runs_the_programs_code_still_keeps_what_it_names() {
        for src in [
            "fn keep(t):\n    let l = []\n    l.append(t)\n    return 1\nfn f(x):\n    return [i for i in range(keep(x))]\n",
            "fn make(t):\n    let l = []\n    l.append(t)\n    return || 1\nfn f(x):\n    return [i for i in range(make(x)())]\n",
            "fn range(t):\n    return [t]\nfn f(x):\n    return [i for i in range(x.shape[0])]\n",
            "fn len(t):\n    return 1\nfn f(x):\n    return [i for i in range(len(x))]\n",
            "fn f(x, range):\n    return [i for i in range(x.shape[0])]\n",
        ] {
            let a = analyze_src(src);
            assert!(!a.param_is_captive("f", 0), "{src}");
        }
    }

    /// A condition, an index and a nested condition are not walked for a
    /// temporary: a name in one of them is kept as before.
    #[test]
    fn a_name_used_besides_a_range_bound_is_still_kept() {
        let keep = "fn keep(fs, t):\n    fs.append(t)\n    return 0\n";
        for body in [
            "    return [i for i in range(x.shape[0]) if keep(fs, x) == 0]\n",
            "    return [ys[keep(fs, x)] for i in range(x.shape[0])]\n",
            "    return [[j for j in [1] if keep(fs, x) == 0] for i in range(x.shape[0])]\n",
            "    let y = x\n    return [i for i in range(x.shape[0]) if keep(fs, y) == 0]\n",
            "    return [i for i in range(x.shape[0]) for j in [1] if keep(fs, x) == j]\n",
        ] {
            let a = analyze_src(&format!("{keep}fn f(fs, x, ys):\n{body}"));
            assert!(!a.param_is_captive("f", 1), "{body}");
        }
    }

    /// The same where another statement names it in a part the rules for
    /// temporaries skip: the bound's mention is all that kept it.
    #[test]
    fn a_name_a_skipped_part_keeps_is_not_released_for_a_range_bound() {
        let defs = "fn keep(fs, t):\n    fs.append(t)\n    return 0\nfn make(fs, t):\n    keep(fs, t)\n    return || 1\n";
        for store in [
            "let q = [1 for j in [1] if keep(fs, x) == 0]",
            "ys[keep(fs, x)] = 1",
            "ys[keep(fs, x)] += 1",
            "let q = [ys[keep(fs, x)] for j in [1]]",
            "let q = sum([1 for j in [1] if keep(fs, x) == 0])",
            "let q = make(fs, x)()",
            "let y = x\n    let q = [keep(fs, y) for j in [1]]",
        ] {
            let a = analyze_src(&format!(
                "{defs}fn f(fs, x, ys):\n    {store}\n    return [i for i in range(x.shape[0])]\n"
            ));
            assert!(!a.param_is_captive("f", 1), "{store}");
        }
        // A caller that keeps it that way was covered by its callee's bound.
        let a = analyze_src(&format!(
            "{defs}fn reads(x):\n    return [i for i in range(x.shape[0])]\nfn h(fs, p):\n    let q = [1 for j in [1] if keep(fs, p) == 0]\n    return reads(p)\nfn up(fs, r):\n    return h(fs, r)\nfn only(p):\n    return reads(p)\n"
        ));
        assert!(a.param_is_captive("reads", 0) && a.param_is_captive("only", 0));
        assert!(!a.param_is_captive("h", 1) && !a.param_is_captive("up", 1));
    }

    /// A skipped part that keeps nothing does not hold the parameter back, and
    /// a nested function standing in for a callee leaves the bound as it was.
    #[test]
    fn a_range_bound_is_released_only_where_the_stricter_rules_release_it() {
        let a = analyze_src(
            "fn f(x):\n    let q = [1 for j in [1] if x.shape[0] > j]\n    return [i for i in range(x.shape[0])]\n",
        );
        assert!(a.param_is_captive("f", 0) && a.param_only_reads("f", 0));
        let a = analyze_src(
            "fn g():\n    fn len(t):\n        return 1\n    return len(2)\nfn f(x):\n    return [i for i in range(x.shape[0])]\n",
        );
        assert!(!a.param_is_captive("f", 0));
        assert!(!a.param_only_reads("f", 0));
        // `max(x, x)` here calls the builtin, which can be `x` itself, and is
        // judged by the nested function.
        let a = analyze_src(
            "fn f(x, out):\n    if len(out) > 100:\n        fn max(a, b):\n            return 1\n    out.append(max(x, x))\n    return [i for i in range(x.shape[0])]\n",
        );
        assert!(!a.param_is_captive("f", 0));
        assert!(!a.param_only_reads("f", 0));
    }

    #[test]
    fn disabled_analysis_reports_nothing_captive() {
        let a = EscapeAnalysis::disabled();
        assert!(!a.param_is_captive("anything", 0));
    }

    /// `src` analysed with `imported` proven by earlier modules, proving
    /// `export` for later ones, as a module that declares the imported names
    /// and `go`. A value named `own` is a model `Lib`; no other has a type.
    fn analyze_proving(src: &str, export: &[&str], imported: &[(&str, &[bool])]) -> EscapeAnalysis {
        let mut interner = Interner::new();
        let defs = parse_defs(src, &mut interner);
        let names = |keys: Vec<&str>| keys.into_iter().map(String::from).collect();
        let proofs = Proofs {
            imported: imported.iter().map(|(k, r)| (k.to_string(), r.to_vec())).collect(),
            own: names(vec!["go"]),
            export: names(export.to_vec()),
            ..Proofs::default()
        };
        let modules = Modules {
            declared: imported.iter().map(|(k, _)| k.to_string()).collect(),
            ..Modules::default()
        };
        let resolve = |sym: Symbol| interner.resolve(sym.0).unwrap_or("<unknown>").to_string();
        let receiver = |object: &Expr| match &object.kind {
            ExprKind::Ident(sym) if resolve(*sym) == "own" => Receiver::Model("Lib".to_string()),
            _ => Receiver::Unknown,
        };
        EscapeAnalysis::analyze_with_proofs(&defs, &modules, &proofs, &receiver, &resolve)
    }

    #[test]
    fn a_proof_for_export_never_takes_a_method_by_its_name() {
        let src = "model Lib:
    fn step(self, x: Tensor) -> Tensor:
        return x * 2.0
fn untyped(h, p: Tensor) -> Tensor:
    return h.step(p)
fn typed(own: Lib, p: Tensor) -> Tensor:
    return own.step(p)
";
        let a = analyze_proving(src, &["Lib::step", "untyped", "typed"], &[]);
        assert_eq!(a.proven_for_export("Lib::step"), Some(&[true][..]));
        assert_eq!(a.proven_for_export("typed"), Some(&[true, true][..]));
        assert_eq!(a.proven_for_export("untyped").map(|r| r[1]), Some(false));
        // This compile's own walk does take the only `step` there is.
        assert!(a.param_only_reads("untyped", 1));
    }

    #[test]
    fn a_proof_for_export_takes_only_a_call_it_knows() {
        let src = "fn dbl(c: Tensor) -> Tensor:
    return c * 2.0
fn by_param(dbl: (Tensor) -> Tensor, x: Tensor) -> Tensor:
    return dbl(x)
fn by_local(x: Tensor) -> Tensor:
    let dbl = make()
    return dbl(x)
fn direct(x: Tensor) -> Tensor:
    return dbl(x)
";
        let a = analyze_proving(src, &["dbl", "by_param", "by_local", "direct"], &[]);
        assert_eq!(a.proven_for_export("direct"), Some(&[true][..]));
        assert_eq!(a.proven_for_export("by_param").map(|r| r[1]), Some(false));
        assert_eq!(a.proven_for_export("by_local"), Some(&[false][..]));
        // `dbl` is not listed, as a decorated function is not.
        let a = analyze_proving(src, &["direct"], &[]);
        assert_eq!(a.proven_for_export("direct"), Some(&[false][..]));
        assert_eq!(a.proven_for_export("dbl"), None);
        let a = analyze_proving("fn go(x: Tensor) -> Tensor:\n    return later(x)\n", &["go"], &[]);
        assert_eq!(a.proven_for_export("go"), Some(&[false][..]));
        let later: &[(&str, &[bool])] = &[("later", &[true])];
        let a = analyze_proving("fn go(x: Tensor) -> Tensor:\n    return later(x)\n", &["go"], later);
        assert_eq!(a.proven_for_export("go"), Some(&[true][..]));
    }

    #[test]
    fn nothing_is_proven_for_export_where_a_nested_function_takes_a_builtins_name() {
        let src = "fn go(x: Tensor) -> Tensor:
    fn sum(t: Tensor) -> Tensor:
        return t
    return x * 1.0
";
        assert_eq!(analyze_proving(src, &["go"], &[]).proven_for_export("go"), None);
    }

    #[test]
    fn an_earlier_modules_proof_applies_only_to_a_call_known_to_run_it() {
        // The bodies hand their argument back; the proofs say otherwise, so
        // a true answer below is the proof's.
        let src = "model Lib:
    fn read(self, c: Tensor) -> Tensor:
        return c
fn typed(own: Lib, p: Tensor):
    own.read(p)
fn guessed(h, p: Tensor):
    h.read(p)
";
        let a = analyze_proving(src, &[], &[("Lib::read", &[true])]);
        assert!(a.param_only_reads("Lib::read", 0));
        assert!(a.param_only_reads("typed", 1));
        assert!(!a.param_only_reads("guessed", 1));
        assert!(!a.param_is_captive("typed", 1), "the rules for temporaries walk the body");
        // A function without a body here, by name.
        let by_name = "fn go(p: Tensor):
    peek_at(p)
fn other(p: Tensor):
    peek_at(p)
fn shadowed(peek_at: (Tensor) -> Tensor, p: Tensor):
    peek_at(p)
";
        let a = analyze_proving(by_name, &[], &[("peek_at", &[true])]);
        assert!(a.param_only_reads("go", 0));
        // `other` is not a body of this module's own, and `shadowed` calls a value.
        assert!(!a.param_only_reads("other", 0));
        assert!(!a.param_only_reads("shadowed", 1));
        let a = analyze_proving(by_name, &[], &[("peek_at", &[true, true])]);
        assert!(!a.param_only_reads("go", 0), "a proof of another arity");
    }
}
