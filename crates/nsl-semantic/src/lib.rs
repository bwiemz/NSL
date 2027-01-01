pub mod array_args;
pub mod builtins;
pub mod cep;
pub mod cfie;
pub mod cftp;
pub mod cpkd;
pub mod csha;
pub mod checker;
pub mod cpdt;
pub mod context_parallel;
/// Milestone A: the decorator namespace, closed (known names + typed
/// refusals for documented-but-unimplemented ones).
pub mod decorator_registry;
pub mod determinism;
pub mod effects;
pub mod export;
pub mod fp8;
pub mod inspect;
mod late_element;
pub mod moe;
pub mod nan_analysis;
pub mod optim_config;
pub mod quant_requests;
pub mod ownership;
pub mod pipeline;
pub mod ownership_walker;
pub mod resolve;
pub mod scope;
pub mod shapes;
pub mod speculative;
pub mod train_config;
pub mod types;
pub mod vmap;
pub mod wrga;

use std::collections::{HashMap, HashSet};

use nsl_ast::{Module, Symbol};
use nsl_errors::{Diagnostic, Level};
use nsl_lexer::Interner;

use crate::checker::{TypeChecker, TypeMap};
use crate::export::WeightIndexMap;
use crate::scope::ScopeMap;
use crate::types::Type;

/// Maps imported symbol names to their resolved types from other modules.
pub type ImportTypes = HashMap<Symbol, Type>;

/// Declared parameter names (without `self`) of callables, keyed as the
/// checker keys its own module's: a free function or a model constructor is
/// `(None, name)`, a method is `(Some(model), method)`.
pub type ParamNames = HashMap<(Option<Symbol>, Symbol), Vec<Symbol>>;

/// What a module can know about the callables it imports, beyond their
/// types: their parameter NAMES. Types carry none, and codegen binds
/// arguments by position, so without this `f(b = 1, a = 2)` on an imported
/// `f(a, b)` ran as `f(a = 1, b = 2)` with no diagnostic.
#[derive(Debug, Clone, Default)]
pub struct ImportedParamNames {
    /// `from m import f` / `from m import f as g` / `from m import *`:
    /// functions and constructors under their LOCAL name, methods under the
    /// model's declared name (a receiver's type keeps that name whatever the
    /// import was called).
    pub direct: ParamNames,
    /// `import m as alias`: the module's own table, reached as `alias.f(...)`.
    pub modules: HashMap<Symbol, ParamNames>,
}

/// The parameter names of every function, model constructor and method
/// declared at the top level of `stmts` (decorated declarations included).
pub fn declared_param_names(stmts: &[nsl_ast::stmt::Stmt], interner: &Interner) -> ParamNames {
    use nsl_ast::stmt::StmtKind;
    let names = |params: &[nsl_ast::decl::Param]| -> Vec<Symbol> {
        params
            .iter()
            .map(|p| p.name)
            .filter(|n| interner.resolve(n.0) != Some("self"))
            .collect()
    };
    let mut out = ParamNames::new();
    for stmt in stmts {
        let mut inner = stmt;
        while let StmtKind::Decorated { stmt: wrapped, .. } = &inner.kind {
            inner = wrapped;
        }
        match &inner.kind {
            StmtKind::FnDef(fn_def) => {
                out.insert((None, fn_def.name), names(&fn_def.params));
            }
            StmtKind::ModelDef(model_def) => {
                out.insert((None, model_def.name), names(&model_def.params));
                for member in &model_def.members {
                    if let nsl_ast::decl::ModelMember::Method(method, _) = member {
                        out.insert((Some(model_def.name), method.name), names(&method.params));
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Per-function ownership metadata extracted during M38a analysis.
#[derive(Debug, Clone, Default)]
pub struct FunctionOwnershipInfo {
    /// Parameters that are consumed (moved) by this function.
    pub linear_params: Vec<Symbol>,
    /// Parameters that are @shared (refcounted, multiple uses OK).
    pub shared_params: Vec<Symbol>,
}

/// A spelling the checker accepts that means a longer one. The front end
/// writes the longer one in place of the expression it is keyed by, so every
/// later pass (autodiff, training, ownership analyses) sees one form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rewrite {
    /// The callee `e` of `self.layer(x)`, `blocks[i](x)` or `Linear(4, 4)(x)`,
    /// typed as a model: `e.forward`. Left as written where `e` may be the
    /// model's class and not an instance ([`AnalysisResult::class_values`]).
    CallForward,
    /// The shape `e` of `zeros(n)` or `x.reshape(-1)`, one int: `[e]`.
    ListOfOne,
    /// The pipe `e` into a builtin, `x |> sin` or `x |> clamp(0.0, 1.0)`:
    /// the call it stands for, `sin(x)` or `clamp(x, 0.0, 1.0)`. Also a pipe
    /// into a value that [`Rewrite::CallValue`] is about.
    PipeCall,
    /// The callee `e` of `f(x)` where `f` is a variable or a parameter and
    /// also the name of a function or a builtin: `(e)`, which every later pass
    /// takes for the call of a value that it is, not of what the name means.
    CallValue,
    /// The target `d.k` of an assignment (`d.k = v`, `d.k += v`) where `d` is a
    /// dict: `d["k"]`, which every later pass takes for the store it is. The
    /// symbol is the `k`.
    DictKey(nsl_ast::Symbol),
}

/// A call that hands a model to a function of the program. Where that function
/// uses the parameter as a model without declaring its type, `nsl-cli` gives it
/// a copy for that model class (its `specialize` module).
#[derive(Debug, Clone)]
pub struct ModelArgCall {
    /// The expression that names the function: `f`, or `alias.f`.
    pub callee: nsl_ast::NodeId,
    pub function: nsl_ast::Symbol,
    /// The module alias of `alias.f`.
    pub module: Option<nsl_ast::Symbol>,
    /// The position and type of each model argument.
    pub args: Vec<(usize, Type)>,
}

/// Result of semantic analysis.
pub struct AnalysisResult {
    pub diagnostics: Vec<Diagnostic>,
    pub type_map: TypeMap,
    /// The calls that pass a model to a function, for specialization.
    pub model_calls: Vec<ModelArgCall>,
    /// What the front end is to rewrite before anything reads the program
    /// further, after which it checks it again. See [`Rewrite`].
    pub rewrites: HashMap<nsl_ast::NodeId, Rewrite>,
    /// The models whose class this module takes as a value (`[Linear]`,
    /// `f(Linear)`), rather than constructing it or reading a member of it.
    /// The checker's types do not tell such a value from an instance, so
    /// [`Rewrite::CallForward`] is not carried out for these models.
    pub class_values: HashSet<nsl_ast::Symbol>,
    pub scopes: ScopeMap,
    /// M38a: Per-function ownership metadata (function name → info).
    /// Only populated when linear_types analysis is enabled.
    pub ownership_info: HashMap<String, FunctionOwnershipInfo>,
    /// WRGA: validated `@wrga(...)` configurations for later consumption by
    /// `nsl-codegen::wrga::run`.  One entry per decorator occurrence.
    pub wrga_configs: Vec<crate::wrga::WrgaConfig>,
    /// WRGA: validated `@freeze(...)` configurations.
    pub freeze_configs: Vec<crate::wrga::FreezeConfig>,
    /// WRGA: validated `@adapter(...)` configurations.
    pub adapter_configs: Vec<crate::wrga::AdapterConfig>,
    /// CSHA Sprint 2: validated `@csha(...)` configurations, keyed by the
    /// decorated model's name (or the LHS binding name for
    /// `@csha let m = SomeModel()`). The CLI converts these into the
    /// `CompileOptions.csha_configs` side-channel that the CSHA hook in
    /// `nsl-codegen/src/stmt.rs` consults per-model so `level=`, `target=`,
    /// and `disable=` take observable effect on codegen.
    pub csha_configs: Vec<(String, crate::csha::CshaConfig)>,
    /// M62: Maps each `self.<field>` MemberAccess expression NodeId (inside an
    /// `@export` model method) to the declaration-order index of that field in
    /// the model's tensor-weight list.  Consumed by codegen to lower
    /// `self.W` → `load(weight_ptrs + index * 8)`.
    pub weight_index_map: WeightIndexMap,
    /// Cycle-10 §5.3 (Task 3): per-function checkpointing policies, as
    /// parsed from `@checkpoint(policy="...")` kwargs. Consumed by the
    /// `nsl-cli` loader at `crates/nsl-cli/src/loader.rs` (Task 6) to
    /// pass into `WengertExtractor::with_checkpoint_policy`.
    pub checkpoint_policies: HashMap<String, crate::effects::CheckpointPolicy>,
    /// CFTP §4.4 G3 (Sprint 2): validated `@fused_lm_ce(...)` configurations
    /// captured during semantic analysis.  One entry per decorated `train`
    /// block.  Codegen plumbs these via `CompileOptions.fused_ce_configs`
    /// (Sprint 2 wires the collection; Sprint 2.5 will use these to drive
    /// the lowering-site auto-substitution of composite cross_entropy → the
    /// fused linear-CE kernel).
    pub fused_ce_configs: Vec<crate::cftp::FusedCeConfig>,
    /// CPKD: validated `@fused_kl_ce(...)` decorator configs, one per
    /// decorated `distill` block. Codegen plumbs these via
    /// `CompileOptions.fused_kl_ce_configs` (same bridge pattern as
    /// `fused_ce_configs`).
    pub fused_kl_ce_configs: Vec<crate::cpkd::FusedKlCeConfig>,
    /// CFTP §4.3 G2 Strategy 3 (Item 4): validated `@pca(...)` configurations.
    /// One entry per decorator occurrence. Codegen reads these at the
    /// CSHA training-PTX synthesis site so that
    /// `@pca(strategy=per_document)` flips
    /// `PerDocAdmitConfig::enable_per_doc_cta=true` for the planner.
    /// Pre-Item-4 the validated config was dropped at
    /// `nsl_semantic::checker::stmt::stmt_decorator`.
    pub pca_configs: Vec<crate::cftp::PcaConfig>,
}

/// Run semantic analysis on a parsed module (single-file, backward compatible).
pub fn analyze(module: &Module, interner: &mut Interner) -> AnalysisResult {
    analyze_with_imports(module, interner, &HashMap::new(), false)
}

/// Run semantic analysis with pre-resolved import types from other modules.
pub fn analyze_with_imports(
    module: &Module,
    interner: &mut Interner,
    import_types: &ImportTypes,
    linear_types: bool,
) -> AnalysisResult {
    analyze_with_import_context(
        module,
        interner,
        import_types,
        &ImportedParamNames::default(),
        linear_types,
    )
}

/// [`analyze_with_imports`], plus the parameter names of the imported
/// callables, so a named argument to one of them is checked against its
/// declaration exactly as a call to a function of this module is.
pub fn analyze_with_import_context(
    module: &Module,
    interner: &mut Interner,
    import_types: &ImportTypes,
    import_param_names: &ImportedParamNames,
    linear_types: bool,
) -> AnalysisResult {
    let mut scopes = ScopeMap::new();

    // Phase 1: Register built-in types and functions
    builtins::register_builtins(&mut scopes, interner);

    // Phase 2: Run the type checker with import context
    let mut checker = TypeChecker::new(interner, &mut scopes);
    checker.set_import_types(import_types);
    checker.set_import_param_names(import_param_names);
    checker.check_module(module);

    // M51: Effect analysis is now integrated into TypeChecker — propagation
    // and validation run at the end of check_module(). Diagnostics are merged.

    // Extract results from type checker, releasing its borrows on interner/scopes
    let names = checker.names;
    let learned = checker.learned;
    let mut diagnostics = checker.diagnostics;
    let type_map = checker.type_map;
    let model_calls = checker.model_calls;
    let rewrites = checker.rewrites;
    let class_values = checker.class_values;
    let wrga_configs = checker.wrga_configs;
    let freeze_configs = checker.freeze_configs;
    let adapter_configs = checker.adapter_configs;
    let csha_configs = checker.csha_configs;
    // Checkpoint policies, for codegen.
    let checkpoint_policies = checker.effect_checker.checkpoint_policies().clone();
    let fused_ce_configs = checker.fused_ce_configs;
    let fused_kl_ce_configs = checker.fused_kl_ce_configs;
    let pca_configs = checker.pca_configs;

    // Advise annotating a `[]` or `{}` only where the module, with the
    // annotation written, has no new error. All are tried at once and only a
    // set that fails is split, in so many checks of the module at the most;
    // what is left then is not advised. Nothing else of those checks is kept.
    let mut groups = vec![late_element::advise(module, &names, &type_map, interner, learned)];
    let mut assumed = HashMap::new();
    let mut checks = 16;
    while checks > 0
        && let Some(mut group) = groups.pop()
    {
        if group.is_empty() {
            continue;
        }
        checks -= 1;
        let mut scopes = ScopeMap::new();
        builtins::register_builtins(&mut scopes, interner);
        let mut checker = TypeChecker::new(interner, &mut scopes);
        checker.set_import_types(import_types);
        checker.set_import_param_names(import_param_names);
        checker.assumed_types = assumed.clone();
        checker.assumed_types.extend(group.iter().map(|advice| (advice.def, advice.ty.clone())));
        checker.check_module(module);
        let known = |new: &Diagnostic| {
            diagnostics.iter().any(|old| {
                old.message == new.message
                    && old.labels.first().map(|l| l.span) == new.labels.first().map(|l| l.span)
            })
        };
        if checker.diagnostics.iter().all(|d| d.level != Level::Error || known(d)) {
            assumed = checker.assumed_types;
            diagnostics.extend(group.into_iter().map(|advice| advice.warning));
        } else if group.len() > 1 {
            let second = group.split_off(group.len() / 2);
            groups.extend([second, group]);
        }
    }

    // Milestone A: closed decorator namespace. Every decorator anywhere in
    // the module (any host position — the walk reaches member-level vectors
    // the generic visitor skips) must be a known name; documented-but-
    // unimplemented names get their typed refusal; anything else errors with
    // a did-you-mean. Pure-additive like the @export block below.
    // `NSL_ALLOW_UNKNOWN_DECORATORS=1` (set by `--allow-unknown-decorators`)
    // demotes only the UNKNOWN-name error to a warning — the unimplemented
    // refusals stay errors, because accepting them would resurrect exactly
    // the @tie_weights silence this namespace exists to end.
    {
        let allow_unknown =
            std::env::var("NSL_ALLOW_UNKNOWN_DECORATORS").ok().as_deref() == Some("1");
        for u in nsl_ast::decorator_walk::collect_decorators(module) {
            let name = u
                .deco
                .name
                .iter()
                .map(|s| interner.resolve(s.0).unwrap_or(""))
                .collect::<Vec<_>>()
                .join(".");
            if name.is_empty() || crate::decorator_registry::find(&name).is_some() {
                continue;
            }
            if let Some(msg) = crate::decorator_registry::unimplemented_refusal(&name) {
                diagnostics.push(
                    Diagnostic::error(msg.to_string())
                        .with_label(u.deco.span, "unimplemented decorator"),
                );
                continue;
            }
            let suggestion = crate::decorator_registry::suggest(&name)
                .map(|s| format!("; did you mean @{s}?"))
                .unwrap_or_default();
            let msg = format!(
                "unknown decorator @{name} on {}{suggestion}",
                u.host.describe(),
            );
            diagnostics.push(if allow_unknown {
                Diagnostic::warning(msg).with_label(u.deco.span, "unknown decorator")
            } else {
                Diagnostic::error(msg).with_label(u.deco.span, "unknown decorator")
            });
        }
    }

    // M62: Run `@export` decorator validation.  Pure-additive — appends
    // diagnostics without touching other analysis state.  Also returns the
    // weight-index side-table for codegen consumption.
    let (export_diags, weight_index_map) = crate::export::validate_exports(module, interner);
    diagnostics.extend(export_diags);

    // WRGA paper §8.2: validate `@wrga(adapter=<Ident>, ...)` references to
    // user-defined adapter models.  Runs after `check_module` so all top-
    // level model declarations are visible; reports undeclared / empty /
    // forward-less adapters loudly.
    {
        let resolve = |sym: nsl_ast::Symbol| {
            interner.resolve(sym.0).unwrap_or("<unknown>").to_string()
        };
        let custom_adapter_diags = crate::wrga::validate_wrga_custom_adapters(
            &wrga_configs,
            module,
            &scopes,
            &resolve,
        );
        diagnostics.extend(custom_adapter_diags);
    }

    // M38a: Run ownership analysis when --linear-types is active.
    // Runs after type checking so we have the TypeMap for tensor type detection.
    let mut ownership_info = HashMap::new();
    if linear_types {
        let (ownership_diags, info) = ownership_walker::analyze_ownership(
            module, interner, &type_map, &scopes,
        );
        diagnostics.extend(ownership_diags);
        ownership_info = info;
    }

    AnalysisResult {
        diagnostics,
        type_map,
        model_calls,
        rewrites,
        class_values,
        scopes,
        ownership_info,
        wrga_configs,
        freeze_configs,
        adapter_configs,
        csha_configs,
        weight_index_map,
        checkpoint_policies,
        fused_ce_configs,
        fused_kl_ce_configs,
        pca_configs,
    }
}
