mod array_ops;
mod block;
mod decl;
mod expr;
mod model;
mod containers;
mod ops;
mod returns;
mod shadowing;
mod stmt;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};

use nsl_ast::block::*;
use nsl_ast::decl::*;
use nsl_ast::expr::*;
use nsl_ast::operator::*;
use nsl_ast::pattern::PatternKind;
use nsl_ast::stmt::*;
use nsl_ast::types::TypeExprKind;
use nsl_ast::{AstArena, ExprId, Module, NodeId, PatternId, StmtId, Symbol, TypeExprId};
use nsl_errors::{Diagnostic, Span};
use nsl_lexer::Interner;

use crate::resolve::TypeResolver;
use crate::scope::*;
use crate::shapes;
use crate::types::*;

/// Maps each expression NodeId to its resolved Type (backed by `TypePool` + dense `Vec<TypeId>`).
pub type TypeMap = crate::types::TypeMap;

/// See `TypeChecker::retyped_by_loop`.
struct LoopRetype {
    function: Option<ScopeId>,
    ty: Type,
    at: Span,
    /// The blocks around the loop, and what holds them.
    around: Vec<ScopeId>,
}

pub struct TypeChecker<'a> {
    pub arena: &'a AstArena,
    pub interner: &'a mut Interner,
    pub scopes: &'a mut ScopeMap,
    pub diagnostics: Vec<Diagnostic>,
    pub type_map: TypeMap,
    /// See [`crate::ModelArgCall`].
    pub(crate) model_calls: Vec<crate::ModelArgCall>,
    /// See [`crate::Rewrite`].
    pub(crate) rewrites: HashMap<NodeId, crate::Rewrite>,
    /// The bindings that name a model class (its declaration or an import of
    /// it), so that the name used as a value is known to be the class.
    pub(crate) class_bindings: HashSet<(ScopeId, Symbol)>,
    /// See [`crate::AnalysisResult::class_values`].
    pub(crate) class_values: HashSet<Symbol>,
    /// The object of the member access being checked: `M` of `M.f`, which
    /// takes a member of the class and not the class.
    member_object: Option<NodeId>,
    /// The bindings a `fn` or an import declares. A call of any other binding
    /// of the program is a call of a function value, whose effects its name
    /// does not tell.
    pub(crate) fn_bindings: HashSet<(ScopeId, Symbol)>,
    /// The bindings that hold a value: variables, parameters and pattern
    /// names.
    pub(crate) value_bindings: HashSet<(ScopeId, Symbol)>,
    /// The names that also mean something else than a local value. See the
    /// `shadowing` module.
    pub(crate) program_names: HashSet<Symbol>,
    /// Those of them that the program declares or imports itself.
    pub(crate) declared_names: HashSet<Symbol>,
    /// The function each function body's scope belongs to.
    pub(crate) fn_bodies: HashMap<ScopeId, Symbol>,
    pub effect_checker: crate::effects::EffectChecker,
    current_scope: ScopeId,
    current_return_type: Option<Type>,
    /// The scope that the innermost train or distill block being checked
    /// stands in.
    train_block: Option<ScopeId>,
    /// Variables that a later `for` or `while let` reused for a value of
    /// another type, by the scope that declares them: the function the loop
    /// was in, the type the loop gave the name, and where it did so. Code
    /// generation leaves the loop's value behind, so the name cannot be used
    /// again until it is declared again.
    retyped_by_loop: HashMap<(ScopeId, Symbol), LoopRetype>,
    /// Parameters declared without a type, by the scope that declares them.
    /// The flag says that no dict can be handed to one: a call checks it.
    untyped_params: HashMap<(ScopeId, Symbol), bool>,
    /// The expression being called: its `.name` looks up a method.
    callee: Option<NodeId>,
    /// The callees of the calls that never come back (`exit(..)`,
    /// `assert(false)`): a path through one needs no `return`.
    diverging_calls: HashSet<NodeId>,
    /// Each enum of this module and its variants, known before any is checked:
    /// a forward call's `match` is judged against them.
    enum_variants: Vec<(Symbol, Vec<Symbol>)>,
    /// The scopes of `grad` block and train step bodies, which record on the
    /// autodiff tape, with what to call each.
    tape_scopes: Vec<(ScopeId, &'static str)>,
    /// The scopes of `step`, `eval` and callback bodies, which run again.
    repeating_scopes: HashSet<ScopeId>,
    /// Names bound by a pattern or a body's parameter in that scope: each is a
    /// variable of its own, not the one of that name further out.
    own_bindings: HashSet<(ScopeId, Symbol)>,
    /// M51: Tracks callee function names during function body checking
    /// for effect call graph construction.
    current_callees: Vec<String>,
    /// Effects masked locally by enclosing `provide { ... }:` blocks.
    active_provides: crate::effects::EffectSet,
    /// Callees paired with the `active_provides` mask at each call site.
    fn_callees_masked: Vec<(String, crate::effects::EffectSet)>,
    /// Direct (non-call) effects observed in the current function body.
    current_local_effects: crate::effects::EffectSet,
    /// Declared `fails { ... }` error types for the enclosing function, if any.
    current_fails: Option<Vec<Symbol>>,
    /// Declared `fails { ... }` error types per function symbol.
    fn_fails: HashMap<Symbol, Vec<Symbol>>,
    /// Pre-resolved types for imported symbols (from other modules).
    import_types: HashMap<Symbol, Type>,
    #[cfg(feature = "experimental-wrga")]
    pub wrga_configs: Vec<crate::wrga::WrgaConfig>,
    #[cfg(feature = "experimental-wrga")]
    pub freeze_configs: Vec<crate::wrga::FreezeConfig>,
    #[cfg(feature = "experimental-wrga")]
    pub adapter_configs: Vec<crate::wrga::AdapterConfig>,
    #[cfg(feature = "experimental-csha")]
    pub csha_configs: Vec<(String, crate::csha::CshaConfig)>,
    #[cfg(feature = "experimental-cpdt")]
    pub cpdt_decorator_span: Option<nsl_ast::Span>,
    pub fused_ce_configs: Vec<crate::cftp::FusedCeConfig>,
    #[cfg(feature = "experimental-cpkd")]
    pub fused_kl_ce_configs: Vec<crate::cpkd::FusedKlCeConfig>,
    /// CFTP §4.3 G2 Strategy 3: `@pca(...)` configs captured during
    /// semantic analysis (one per decorated `train` / `dataset` block).
    /// Consumed by codegen at `maybe_synthesize_csha_training_ptx` to
    /// route the planner to the per-document CTA kernel when the user
    /// explicitly requests `@pca(strategy=per_document)`.
    /// Replaces the pre-Item-4 behaviour where `validate_pca_decorator`
    /// returned a value that was immediately dropped.
    pub pca_configs: Vec<crate::cftp::PcaConfig>,
    /// Declared parameter names (without `self`) of this module's callables.
    /// A free function or a model constructor is keyed `(None, name)`; a
    /// method is keyed `(Some(model), method)`, so a call is only ever judged
    /// against the declaration it resolves to — never against a same-named
    /// method of another (possibly imported) model. `check_call` uses it to
    /// refuse a named argument that is not in its parameter's position — see
    /// `check_named_argument_order`.
    pub(crate) call_param_names: HashMap<(Option<Symbol>, Symbol), Vec<Symbol>>,
    /// For each model this module declares, its constructor's parameter
    /// count and whether any of them is written with a default (which code
    /// generation does not implement): a constructor call is held to it.
    pub(crate) model_ctor_params: HashMap<Symbol, (usize, bool)>,
    /// The names imports bound to a model declaration. With the keys of
    /// `model_ctor_params`, these are the names a call constructs a model by;
    /// a call of any other model-typed name runs an instance's `forward`.
    pub(crate) imported_models: HashSet<Symbol>,
    /// The same, for callables imported from other modules (supplied by the
    /// module loader, which has their declarations). Consulted after
    /// `call_param_names`, so a declaration in this module shadows an import
    /// of the same name.
    pub(crate) import_param_names: crate::ImportedParamNames,
}

impl<'a> TypeChecker<'a> {
    pub fn new(interner: &'a mut Interner, scopes: &'a mut ScopeMap, arena: &'a AstArena) -> Self {
        Self {
            arena,
            interner,
            scopes,
            diagnostics: Vec::new(),
            type_map: TypeMap::new(),
            model_calls: Vec::new(),
            rewrites: HashMap::new(),
            class_bindings: HashSet::new(),
            class_values: HashSet::new(),
            member_object: None,
            fn_bindings: HashSet::new(),
            value_bindings: HashSet::new(),
            program_names: HashSet::new(),
            declared_names: HashSet::new(),
            fn_bodies: HashMap::new(),
            effect_checker: crate::effects::EffectChecker::new(),
            current_scope: ScopeId::ROOT,
            current_return_type: None,
            train_block: None,
            retyped_by_loop: HashMap::new(),
            untyped_params: HashMap::new(),
            callee: None,
            diverging_calls: HashSet::new(),
            enum_variants: Vec::new(),
            tape_scopes: Vec::new(),
            repeating_scopes: HashSet::new(),
            own_bindings: HashSet::new(),
            current_callees: Vec::new(),
            active_provides: crate::effects::EffectSet::PURE,
            fn_callees_masked: Vec::new(),
            current_local_effects: crate::effects::EffectSet::PURE,
            current_fails: None,
            fn_fails: HashMap::new(),
            import_types: HashMap::new(),
            #[cfg(feature = "experimental-wrga")]
            wrga_configs: Vec::new(),
            #[cfg(feature = "experimental-wrga")]
            freeze_configs: Vec::new(),
            #[cfg(feature = "experimental-wrga")]
            adapter_configs: Vec::new(),
            #[cfg(feature = "experimental-csha")]
            csha_configs: Vec::new(),
            #[cfg(feature = "experimental-cpdt")]
            cpdt_decorator_span: None,
            fused_ce_configs: Vec::new(),
            #[cfg(feature = "experimental-cpkd")]
            fused_kl_ce_configs: Vec::new(),
            pca_configs: Vec::new(),
            call_param_names: HashMap::new(),
            model_ctor_params: HashMap::new(),
            imported_models: HashSet::new(),
            import_param_names: crate::ImportedParamNames::default(),
        }
    }

    /// Record the parameter names of every function, model constructor and
    /// method declared in `module` (decorated declarations included).
    fn collect_call_param_names(&mut self, module: &Module) {
        self.call_param_names = crate::declared_param_names(module, self.interner);
    }

    /// Set pre-resolved import types from other modules.
    pub fn set_import_types(&mut self, import_types: &HashMap<Symbol, Type>) {
        self.import_types = import_types.clone();
    }

    /// Set the parameter names of imported callables (see
    /// [`crate::ImportedParamNames`]).
    pub fn set_import_param_names(&mut self, names: &crate::ImportedParamNames) {
        self.import_param_names = names.clone();
    }

    /// Set pre-resolved effect sets for imported functions and model methods.
    pub fn set_import_effects(
        &mut self,
        effects: &HashMap<String, crate::effects::EffectSet>,
    ) {
        self.effect_checker.set_imported_effects(effects.clone());
    }

    pub fn check_module(&mut self, module: &Module) {
        self.check_module_selective(module, None);
    }

    /// Check `module`, optionally restricting body checking to only top-level
    /// statement indices present in `only_stmts` (when `Some`). Top-level
    /// signature collection always runs over all statements so clean callers
    /// and dirty callees resolve against exact module signatures.
    pub fn check_module_selective(
        &mut self,
        module: &Module,
        only_stmts: Option<&HashSet<usize>>,
    ) -> HashMap<usize, Vec<nsl_errors::Diagnostic>> {
        let stmts = module.stmts();
        // Two-pass: first collect top-level declarations, then check bodies
        self.collect_top_level_decls(stmts);
        self.collect_model_signatures(stmts);
        self.collect_call_param_names(module);
        self.collect_program_names(stmts);

        let mut per_stmt_diags = HashMap::new();
        for (idx, &stmt) in stmts.iter().enumerate() {
            if let Some(allowed) = only_stmts
                && !allowed.contains(&idx)
            {
                continue;
            }
            let start = self.diagnostics.len();
            self.check_stmt(stmt);
            per_stmt_diags.insert(idx, self.diagnostics[start..].to_vec());
        }

        // M51: Propagate effects through call graph and validate assertions.
        if only_stmts.is_none() {
            self.effect_checker.propagate();
            self.effect_checker.validate();
            self.diagnostics.append(&mut self.effect_checker.diagnostics);
        }
        per_stmt_diags
    }

    /// Pre-declare top-level names so forward references work.
    /// Two sub-passes: first imports (so types are available), then declarations.
    fn collect_top_level_decls(&mut self, stmts: &[StmtId]) {
        // Sub-pass 1: Process imports first so imported types are available
        for &stmt in stmts {
            match *self.arena.stmt_kind(stmt) {
                StmtKind::Import(import) => self.check_import(&import),
                StmtKind::FromImport(import) => self.check_from_import(&import),
                _ => {}
            }
        }
        // Sub-pass 2: Pre-declare type/function names
        for &stmt in stmts {
            let span = self.arena.stmt_span(stmt);
            match *self.arena.stmt_kind(stmt) {
                StmtKind::FnDef(fn_def) => {
                    // `check_fn_def` resolves the signature again and
                    // reports what resolving it raises; reporting it here too
                    // printed every signature error twice.
                    let before = self.diagnostics.len();
                    let ty = self.build_fn_type(&fn_def);
                    self.diagnostics.truncate(before);
                    self.declare_symbol(fn_def.name, ty, span, true, false);
                    self.fn_bindings.insert((self.current_scope, fn_def.name));
                    if fn_def.fails_span.is_some() {
                        let syms: Vec<Symbol> = self
                            .arena
                            .types(fn_def.fails)
                            .iter()
                            .filter_map(|&tid| match *self.arena.type_kind(tid) {
                                TypeExprKind::Named(sym) => Some(sym),
                                _ => None,
                            })
                            .collect();
                        self.fn_fails.insert(fn_def.name, syms);
                    }
                }
                StmtKind::ModelDef(model_def) => {
                    // Declare model name as Unknown initially, refined during check
                    self.declare_symbol(model_def.name, Type::Unknown, span, true, false);
                    self.class_bindings.insert((self.current_scope, model_def.name));
                }
                StmtKind::StructDef(struct_def) => {
                    self.declare_symbol(struct_def.name, Type::Unknown, span, true, false);
                }
                StmtKind::EnumDef(enum_def) => {
                    self.declare_symbol(enum_def.name, Type::Unknown, span, true, false);
                    let variants = self
                        .arena
                        .enum_variants(enum_def.variants)
                        .iter()
                        .map(|v| v.name)
                        .collect();
                    self.enum_variants.push((enum_def.name, variants));
                }
                StmtKind::DatasetDef(def) => {
                    self.declare_symbol(def.name, Type::Unknown, span, true, false);
                }
                StmtKind::DatatypeDef(def) => {
                    self.declare_symbol(def.name, Type::Unknown, span, true, false);
                }
                StmtKind::ServeBlock(_) => {
                    // No top-level pre-declaration needed for serve blocks
                }
                StmtKind::Decorated { stmt, .. } => {
                    // Recurse into the inner stmt for pre-declaration
                    self.collect_top_level_decls(&[stmt]);
                }
                _ => {}
            }
        }
    }

    /// Give every model of the module its type -- field types and method
    /// signatures -- before any statement is checked, so that a model may
    /// name one declared after it. A model used to be pre-declared as
    /// `Unknown` and typed only when the checker reached it, so in
    /// `model Net: blocks: [Block; 2] = Block()` ahead of `model Block`, the
    /// field resolved to `Unknown`: the loop over it compiled as a list
    /// iteration and `block.w` as a dict lookup (a misaligned-pointer panic
    /// in `dict.rs`), and `self.b.forward(x)` on a `b: Block` field was
    /// refused as a call on an untyped value.
    ///
    /// Models are typed in an order where the models a field names come
    /// first (a field embeds its model's type). Method signatures may name
    /// models in a cycle, so a second round types them again with every
    /// model known. Bodies and initialisers are checked later, in source
    /// order, by `check_model_def`, which reports any diagnostic resolving
    /// a type raises: the ones raised here are dropped so none is doubled.
    fn collect_model_signatures(&mut self, stmts: &[StmtId]) {
        fn models_in(arena: &AstArena, stmts: &[StmtId], out: &mut Vec<ModelDef>) {
            for &stmt in stmts {
                match *arena.stmt_kind(stmt) {
                    StmtKind::ModelDef(md) => out.push(md),
                    StmtKind::Decorated { stmt, .. } => models_in(arena, &[stmt], out),
                    _ => {}
                }
            }
        }
        fn named_in(arena: &AstArena, ty: TypeExprId, out: &mut Vec<Symbol>) {
            match *arena.type_kind(ty) {
                TypeExprKind::Named(sym) => out.push(sym),
                TypeExprKind::Generic { name, args } => {
                    out.push(name);
                    for &arg in arena.types(args) {
                        named_in(arena, arg, out);
                    }
                }
                TypeExprKind::FixedArray { element_type, .. } => named_in(arena, element_type, out),
                TypeExprKind::Borrow(inner) => named_in(arena, inner, out),
                TypeExprKind::Tuple(items) => {
                    for &t in arena.types(items) {
                        named_in(arena, t, out);
                    }
                }
                _ => {}
            }
        }

        let mut models = Vec::new();
        models_in(self.arena, stmts, &mut models);
        for &md in &models {
            let params = self.arena.params(md.params);
            let has_default = params.iter().any(|p| p.default.is_some());
            self.model_ctor_params.insert(md.name, (params.len(), has_default));
        }
        if models.is_empty() {
            return;
        }
        let index: HashMap<Symbol, usize> =
            models.iter().enumerate().map(|(i, md)| (md.name, i)).collect();
        // Depth-first, field dependencies first. A model already on the
        // stack (a field cycle, which no finite model has) is skipped.
        fn visit(
            arena: &AstArena,
            i: usize,
            models: &[ModelDef],
            index: &HashMap<Symbol, usize>,
            state: &mut [u8],
            order: &mut Vec<usize>,
        ) {
            if state[i] != 0 {
                return;
            }
            state[i] = 1;
            let mut deps = Vec::new();
            for member in arena.model_members(models[i].members) {
                if let ModelMember::LayerDecl { type_ann, .. } = member {
                    named_in(arena, *type_ann, &mut deps);
                }
            }
            for dep in deps {
                if let Some(&j) = index.get(&dep) {
                    visit(arena, j, models, index, state, order);
                }
            }
            state[i] = 2;
            order.push(i);
        }
        let mut state = vec![0u8; models.len()];
        let mut order = Vec::with_capacity(models.len());
        for i in 0..models.len() {
            visit(self.arena, i, &models, &index, &mut state, &mut order);
        }

        let diagnostics_before = self.diagnostics.len();
        for _round in 0..2 {
            for &i in &order {
                let md = &models[i];
                let ty = self.model_signature(md);
                if let Some(info) = self.scopes.lookup_mut(self.current_scope, md.name) {
                    info.ty = ty;
                }
            }
        }
        self.diagnostics.truncate(diagnostics_before);
    }

    /// A model's type from its declaration alone: field types from their
    /// annotations and method signatures, in the scope `check_model_def`
    /// resolves them in (type parameters and constructor parameters
    /// declared). Initialisers and bodies are not looked at.
    fn model_signature(&mut self, model_def: &ModelDef) -> Type {
        let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Model);
        let prev = self.current_scope;
        self.current_scope = scope;
        for param in self.arena.params(model_def.params) {
            let param_ty = param
                .type_ann
                .map(|t| self.resolve_type(t))
                .unwrap_or(Type::Unknown);
            self.declare_symbol(param.name, param_ty, param.span, false, true);
        }
        let mut fields = Vec::new();
        let mut methods = Vec::new();
        for member in self.arena.model_members(model_def.members) {
            match member {
                ModelMember::LayerDecl { name, type_ann, .. } => {
                    fields.push((*name, self.resolve_field_type(*type_ann)));
                }
                ModelMember::Method(fn_def, _) => {
                    methods.push((fn_def.name, self.build_fn_type(fn_def)));
                }
            }
        }
        self.current_scope = prev;
        Type::Model {
            name: model_def.name,
            fields,
            methods,
        }
    }

    // ===== Helpers =====

    /// `return`, `break` and `continue` may not jump out of a body the tape
    /// records: only its end stops the tape, computes the gradient and
    /// releases what was saved for it.
    fn refuse_leaving_tape(&mut self, keyword: &str, to_loop: bool, span: nsl_errors::Span) {
        if let Some(what) = self
            .scopes
            .leaves(self.current_scope, &self.tape_scopes, to_loop)
        {
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "`{keyword}` cannot leave a {what}: the gradient is computed when its body ends"
                ))
                .with_label(span, format!("jumps out of the {what}")),
            );
        }
    }

    fn check_block(&mut self, block: &Block, kind: ScopeKind) {
        let scope = self.scopes.push_scope(self.current_scope, kind);
        let prev = self.current_scope;
        self.current_scope = scope;
        for &s in self.arena.stmts(block.stmts) {
            self.check_stmt(s);
        }
        self.current_scope = prev;
    }

    fn build_fn_type(&mut self, fn_def: &FnDef) -> Type {
        let params: Vec<Type> = self
            .arena
            .params(fn_def.params)
            .iter()
            .filter_map(|p| {
                let name = self.resolve_name(p.name);
                if name == "self" {
                    return None;
                }
                Some(
                    p.type_ann
                        .map(|t| self.resolve_type(t))
                        .unwrap_or(Type::Unknown),
                )
            })
            .collect();
        let ret = fn_def
            .return_type
            .map(|t| self.resolve_type(t))
            .unwrap_or(Type::Void);
        Type::Function {
            params,
            ret: Box::new(ret),
        }
    }

    /// Declare a function's or method's parameters with the types its
    /// signature (`build_fn_type`, which skips `self`) already resolved,
    /// rather than resolving each annotation again: a second resolution
    /// reported every error in a parameter type a second time.
    fn declare_params_from_signature(&mut self, fn_def: &FnDef, fn_ty: &Type) {
        let resolved: Vec<Type> = match fn_ty {
            Type::Function { params, .. } => params.clone(),
            _ => Vec::new(),
        };
        let mut resolved = resolved.into_iter();
        for param in self.arena.params(fn_def.params) {
            if self.resolve_name(param.name) == "self" {
                continue;
            }
            let param_ty = resolved.next().unwrap_or(Type::Unknown);
            self.declare_symbol(param.name, param_ty, param.span, false, true);
            if param.type_ann.is_none() {
                let function = self.scopes.kind(self.current_scope) == ScopeKind::Function;
                self.untyped_params.insert((self.current_scope, param.name), function);
            }
            if let Some(default) = param.default {
                self.check_expr(default);
            }
        }
    }

    /// A model field's declared type. A `[Tensor; N]` field holds its tensors
    /// inline, as a `[Block; N]` field holds its models. Only a bare element
    /// name (`Tensor`) says so: a field written
    /// `[Tensor<[4], f32>; N]` is one untyped slot, which programs use to hold
    /// a list. Elsewhere (a struct field, a parameter) the annotation names no
    /// type of its own, and what is there is a list.
    fn resolve_field_type(&mut self, type_expr: TypeExprId) -> Type {
        use nsl_ast::types::TypeExprKind as T;
        if let T::FixedArray { element_type, size } = *self.arena.type_kind(type_expr)
            && matches!(self.arena.type_kind(element_type), T::Named(_))
        {
            return match self.resolve_type(element_type) {
                Type::Model { name, .. } => Type::FixedModelArray { element_model: name, size },
                element if element.is_tensor() => {
                    Type::FixedTensorArray { element: Box::new(element), size }
                }
                _ => Type::Unknown,
            };
        }
        self.resolve_type(type_expr)
    }

    fn resolve_type(&mut self, type_expr: TypeExprId) -> Type {
        let mut resolver = TypeResolver {
            arena: self.arena,
            interner: self.interner,
            scopes: self.scopes,
            diagnostics: &mut self.diagnostics,
        };
        resolver.resolve(type_expr, self.current_scope)
    }

    fn declare_symbol(
        &mut self,
        name: Symbol,
        ty: Type,
        span: Span,
        is_const: bool,
        is_param: bool,
    ) {
        let info = SymbolInfo {
            ty,
            def_span: span,
            is_const,
            is_param,
            is_used: false,
            is_builtin: false,
        };
        self.retyped_by_loop.remove(&(self.current_scope, name));
        // A `let` writes the variable a loop inside this block left its value in.
        let here = self.current_scope;
        self.retyped_by_loop.retain(|&(_, n), retype| n != name || !retype.around.contains(&here));
        self.untyped_params.remove(&(self.current_scope, name));
        self.class_bindings.remove(&(self.current_scope, name));
        self.fn_bindings.remove(&(self.current_scope, name));
        if is_param {
            self.value_bindings.insert((self.current_scope, name));
        } else {
            self.value_bindings.remove(&(self.current_scope, name));
        }
        if self.scopes.declare(self.current_scope, name, info.clone()).is_err() {
            // NSL allows rebinding (Python-like semantics), so update the existing binding
            if let Some(existing) = self.scopes.lookup_mut(self.current_scope, name) {
                existing.ty = info.ty;
                existing.is_const = info.is_const;
                existing.def_span = info.def_span;
                // A user declaration overwriting a builtin sheds the flag —
                // from here on the name resolves as user code everywhere.
                existing.is_builtin = false;
            }
        }
    }

    fn pattern_element_type(
        &self,
        container_ty: &Type,
        pattern_index: usize,
        rest_index: Option<usize>,
        total_patterns: usize,
    ) -> Type {
        match container_ty {
            Type::Tuple(types) => {
                let actual_index = match rest_index {
                    Some(rest_pos) if pattern_index > rest_pos => {
                        let tail_count = total_patterns.saturating_sub(pattern_index);
                        types.len().saturating_sub(tail_count)
                    }
                    _ => pattern_index,
                };
                types.get(actual_index).cloned().unwrap_or(Type::Unknown)
            }
            Type::List(elem_ty) => (**elem_ty).clone(),
            _ => Type::Unknown,
        }
    }

    fn pattern_rest_type(
        &self,
        container_ty: &Type,
        rest_index: usize,
        total_patterns: usize,
    ) -> Type {
        match container_ty {
            Type::Tuple(types) => {
                let trailing_patterns = total_patterns.saturating_sub(rest_index + 1);
                let end = types.len().saturating_sub(trailing_patterns);
                let start = rest_index.min(end);
                Type::Tuple(types[start..end].to_vec())
            }
            Type::List(elem_ty) => Type::List(elem_ty.clone()),
            _ => Type::Unknown,
        }
    }

    /// Declare a name a pattern binds.
    fn declare_value(&mut self, name: Symbol, ty: Type, span: Span, is_const: bool) {
        self.declare_symbol(name, ty, span, is_const, false);
        self.value_bindings.insert((self.current_scope, name));
    }

    /// Call where the current scope holds only what a pattern or a body's
    /// parameter list just bound.
    pub(crate) fn note_own_bindings(&mut self) {
        let scope = self.current_scope;
        self.own_bindings.extend(self.scopes.names(scope).map(|name| (scope, name)));
    }

    fn declare_pattern(&mut self, pattern: PatternId, ty: &Type) {
        self.declare_pattern_with_const(pattern, ty, false);
    }

    fn declare_pattern_with_const(&mut self, pattern: PatternId, ty: &Type, is_const: bool) {
        let pat_id = self.arena.pattern_id(pattern);
        let pat_span = self.arena.pattern_span(pattern);
        match *self.arena.pattern_kind(pattern) {
            PatternKind::Ident(sym) => {
                // Codegen reads the declared type here: `let x: float = 3`
                // stores a float.
                self.type_map.insert(pat_id, ty.clone());
                self.declare_value(sym, ty.clone(), pat_span, is_const);
            }
            PatternKind::Tuple(pats) | PatternKind::List(pats) => {
                let pats = self.arena.patterns(pats);
                let rest_positions: Vec<usize> = pats
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &pat)| matches!(self.arena.pattern_kind(pat), PatternKind::Rest(_)).then_some(i))
                    .collect();
                let rest_index = rest_positions.first().copied();

                let ty = ty.strip_borrow();
                // `let (a, b) = batch`: a data loader's batch is a dict, and
                // codegen reads the two fields. It refuses any other dict.
                let batch = matches!(ty, Type::Dict(_, value) if value.is_tensor())
                    && pats.len() == 2
                    && pats
                        .iter()
                        .all(|&p| matches!(self.arena.pattern_kind(p), PatternKind::Ident(_) | PatternKind::Wildcard));

                if let (true, Type::Dict(_, value)) = (batch, ty) {
                    for &p in pats {
                        self.declare_pattern_with_const(p, value, is_const);
                    }
                } else if matches!(ty, Type::Tuple(_) | Type::List(_)) {
                    for (i, &p) in pats.iter().enumerate() {
                        match *self.arena.pattern_kind(p) {
                            PatternKind::Rest(Some(sym)) => {
                                let rest_ty = self.pattern_rest_type(ty, i, pats.len());
                                self.declare_value(sym, rest_ty, self.arena.pattern_span(p), is_const);
                            }
                            PatternKind::Rest(None) => {}
                            _ => {
                                let elem_ty = self.pattern_element_type(ty, i, rest_index, pats.len());
                                self.declare_pattern_with_const(p, &elem_ty, is_const);
                            }
                        }
                    }
                } else {
                    self.refuse_unpacking(ty, pat_span);
                    for &p in pats {
                        self.declare_pattern_with_const(p, &Type::Unknown, is_const);
                    }
                }
            }
            PatternKind::Wildcard => {} // Don't bind anything
            PatternKind::Rest(Some(sym)) => {
                self.declare_value(sym, Type::Unknown, pat_span, is_const);
            }
            _ => {} // Literal, Constructor, etc. — no bindings in M2
        }
    }

    /// Report unpacking a value of type `ty`, which is known to have no
    /// positions to take apart. Unpacking one read whatever its address held.
    fn refuse_unpacking(&mut self, ty: &Type, span: Span) {
        let (what, hint) = match ty {
            t if t.is_tensor() => (
                "a tensor".to_string(),
                "name it, and take its rows by index: `t[0]`",
            ),
            Type::Dict(..) => (
                "a dict".to_string(),
                "read its entries by key, as in `d[\"name\"]`; a data loader's batch has \
                 the fields `batch.x` and `batch.y`, or `batch.input_ids` and `batch.labels`",
            ),
            Type::Int
            | Type::Float
            | Type::Bool
            | Type::Str
            | Type::F32
            | Type::F64
            | Type::Fp16
            | Type::Bf16
            | Type::Int8
            | Type::Int16
            | Type::Int32
            | Type::Int64
            | Type::Uint8
            | Type::Struct { .. }
            | Type::Enum { .. }
            | Type::Model { .. }
            | Type::Function { .. }
            | Type::QuantizedTensor => (
                format!("a value of type {}", self.describe(ty)),
                "only a tuple or a list can be unpacked",
            ),
            // Not known to be one or the other: the runtime checks.
            _ => return,
        };
        self.error(format!("{what} cannot be unpacked"), span, hint);
    }

    fn resolve_name(&self, sym: Symbol) -> String {
        self.interner
            .resolve(sym.0)
            .unwrap_or("<unknown>")
            .to_string()
    }
}

/// Simple glob matching supporting `*` as a wildcard that matches any number
/// of characters (including zero). Uses a two-pointer / DP-lite approach.
fn glob_match(pattern: &str, text: &str) -> bool {
    let pat: Vec<char> = pattern.chars().collect();
    let txt: Vec<char> = text.chars().collect();
    let (plen, tlen) = (pat.len(), txt.len());

    let mut pi = 0;
    let mut ti = 0;
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0;

    while ti < tlen {
        if pi < plen && (pat[pi] == txt[ti] || pat[pi] == '?') {
            pi += 1;
            ti += 1;
        } else if pi < plen && pat[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }

    while pi < plen && pat[pi] == '*' {
        pi += 1;
    }

    pi == plen
}

/// A scalar float type (the checker's `float`, or a sized float).
pub(crate) fn is_float_scalar(ty: &Type) -> bool {
    dtype_rank(ty).0 == 2
}

/// What to say where a float stands for an int: `/` is true division.
pub(crate) fn float_where_int_hint(arena: &AstArena, expr: ExprId) -> &'static str {
    if matches!(arena.expr_kind(expr), ExprKind::BinaryOp { op: BinOp::Div, .. }) {
        "`/` is true division and gives a float; use `//` for integer division"
    } else {
        "an int is needed here: use `//` for integer division, or `int(...)`"
    }
}
