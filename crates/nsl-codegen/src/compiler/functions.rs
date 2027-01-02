use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{types as cl_types, Function, InstBuilder, MemFlagsData, UserFuncName, Value};
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::Module;

use nsl_ast::arena::AstArena;
use nsl_ast::decl::ModelMember;
use nsl_ast::DecoratorSlice;
use nsl_ast::expr::ExprKind;
use nsl_ast::ExprId;
use nsl_ast::PatternId;
use nsl_ast::stmt::StmtKind;
use nsl_ast::StmtId;
use nsl_ast::visitor::{walk_expr, walk_stmt, Visitor};
use nsl_semantic::types::Type;

use super::{Compiler, PendingLambda};
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::expr::builtin_returns_owned_ref;
use crate::tuple_ownership::unparen;
use crate::types::pointer_type;

fn model_def_from_stmt(arena: &AstArena, stmt: StmtId) -> Option<nsl_ast::decl::ModelDef> {
    match arena.stmt_kind(stmt) {
        StmtKind::ModelDef(md) => Some(md.clone()),
        StmtKind::Decorated { stmt: inner, .. } => match arena.stmt_kind(*inner) {
            StmtKind::ModelDef(md) => Some(md.clone()),
            _ => None,
        },
        _ => None,
    }
}

/// Every name `stmts` bind to a value: variables, and the parameters of
/// functions, methods and lambdas.
fn bound_anywhere(arena: &AstArena, stmts: &[StmtId]) -> std::collections::HashSet<nsl_ast::Symbol> {
    struct Bound(std::collections::HashSet<nsl_ast::Symbol>);
    impl Visitor for Bound {
        fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
            match arena.stmt_kind(stmt) {
                StmtKind::FnDef(def) => {
                    self.0.extend(arena.params(def.params).iter().map(|p| p.name));
                }
                StmtKind::ModelDef(md) => {
                    for member in arena.model_members(md.members) {
                        if let ModelMember::Method(def, _) = member {
                            self.0.extend(arena.params(def.params).iter().map(|p| p.name));
                        }
                    }
                }
                _ => {}
            }
            walk_stmt(self, arena, stmt);
        }
        fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
            if let ExprKind::Lambda { params, .. } = arena.expr_kind(expr) {
                self.0.extend(arena.lambda_params(*params).iter().map(|p| p.name));
            }
            walk_expr(self, arena, expr);
        }
        fn visit_pattern(&mut self, arena: &AstArena, pattern: PatternId) {
            crate::dict_lifetime::collect_pattern_syms(arena, pattern, &mut self.0);
        }
    }
    let mut bound = Bound(Default::default());
    for &stmt in stmts {
        bound.visit_stmt(arena, stmt);
    }
    bound.0
}

/// The names of the functions declared inside a function, a method or a block.
fn nested_function_names(arena: &AstArena, stmts: &[StmtId]) -> Vec<nsl_ast::Symbol> {
    struct Names {
        depth: u32,
        found: Vec<nsl_ast::Symbol>,
    }
    impl Visitor for Names {
        fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
            // A decorator or a model is not a level: its functions are not
            // nested in one.
            match arena.stmt_kind(stmt) {
                StmtKind::FnDef(def) => {
                    if self.depth > 0 {
                        self.found.push(def.name);
                    }
                    self.depth += 1;
                    walk_stmt(self, arena, stmt);
                    self.depth -= 1;
                }
                StmtKind::Decorated { .. } => walk_stmt(self, arena, stmt),
                StmtKind::ModelDef(md) => {
                    for member in arena.model_members(md.members) {
                        if let ModelMember::Method(def, _) = member {
                            self.depth += 1;
                            self.visit_block(arena, &def.body);
                            self.depth -= 1;
                        }
                    }
                }
                _ => {
                    self.depth += 1;
                    walk_stmt(self, arena, stmt);
                    self.depth -= 1;
                }
            }
        }
    }
    let mut names = Names {
        depth: 0,
        found: Vec::new(),
    };
    for &stmt in stmts {
        names.visit_stmt(arena, stmt);
    }
    names.found
}

/// Whether a value of this type can hold no tensor.
fn holds_no_tensor(ty: &nsl_semantic::types::Type) -> bool {
    use nsl_semantic::types::Type;
    match ty.strip_borrow() {
        Type::Int
        | Type::Float
        | Type::Bool
        | Type::Str
        | Type::Void
        | Type::NoneType
        | Type::F32
        | Type::F64
        | Type::Fp16
        | Type::Bf16
        | Type::Fp8E4m3
        | Type::Fp8E5m2
        | Type::Int8
        | Type::Int16
        | Type::Int32
        | Type::Int64
        | Type::Int4
        | Type::Uint8 => true,
        Type::List(item) | Type::Optional(item) => holds_no_tensor(item),
        Type::Dict(_, value) => holds_no_tensor(value),
        Type::Tuple(items) => items.iter().all(holds_no_tensor),
        _ => false,
    }
}

/// Whether a value of this type is known to be a list, dict, tuple or struct.
fn lists_containers(ty: &nsl_semantic::types::Type) -> bool {
    use nsl_semantic::types::Type;
    matches!(ty.strip_borrow(), Type::List(item) if is_container(item))
}

fn is_container(ty: &nsl_semantic::types::Type) -> bool {
    use nsl_semantic::types::Type;
    match ty.strip_borrow() {
        Type::List(_) | Type::Dict(..) | Type::Tuple(_) | Type::Struct { .. } => true,
        Type::Optional(item) => is_container(item),
        _ => false,
    }
}

impl Compiler<'_> {
    /// Build the interprocedural parameter-escape facts consumed by call-site
    /// argument lowering (`crate::escape`).
    ///
    /// Must run BEFORE any body is compiled — the whole point is that a call
    /// site can ask about a callee it has not lowered yet. Model methods are
    /// keyed `Model::method` from `models.model_method_bodies`, which is
    /// already populated for source-AD inlining; free functions are keyed by
    /// bare name and collected from the statement list here.
    ///
    /// Until this runs, `self.escape` is `disabled()` — every parameter
    /// escapes, i.e. exactly the pre-analysis behaviour.
    pub fn build_escape_analysis(&mut self, stmts: &[StmtId]) {
        let mut defs: std::collections::HashMap<String, nsl_ast::decl::FnDef> =
            std::collections::HashMap::new();

        fn collect_fn_defs(
            c: &Compiler<'_>,
            stmts: &[StmtId],
            out: &mut std::collections::HashMap<String, nsl_ast::decl::FnDef>,
        ) {
            for &s in stmts {
                match c.arena.stmt_kind(s) {
                    StmtKind::FnDef(f) => {
                        out.insert(c.resolve_sym(f.name).to_string(), f.clone());
                    }
                    StmtKind::Decorated { stmt, .. } => {
                        collect_fn_defs(c, &[*stmt], out);
                    }
                    _ => {}
                }
            }
        }
        collect_fn_defs(self, stmts, &mut defs);
        self.build_new_returns(stmts);
        let local_defs = defs.clone();

        // The free functions of the imported modules (the standard library
        // included). Without their bodies every argument passed to one
        // escaped, so `mse_loss(m.forward(x), y)` stranded the forward
        // output on every training step.
        let imported = &self.compile_options.imported_model.functions;
        let mut modules = crate::escape::Modules::default();
        // Everything a call can reach by name besides a builtin. The function
        // table holds this module's functions, the constructors and the
        // imported functions; the layouts and the imported modules add what
        // is only reached from inside an imported body.
        modules.declared.extend(self.registry.functions.keys().cloned());
        modules.declared.extend(self.types.struct_layouts.keys().cloned());
        modules.declared.extend(imported.declared_names.iter().cloned());
        modules.decorated_methods = imported.decorated_methods.clone();
        modules.fields.extend(
            self.types
                .struct_layouts
                .values()
                .flat_map(|layout| layout.fields.iter().map(|field| field.name.clone())),
        );
        for (module, fns) in &imported.by_module {
            let declares = modules.declares.entry(module.clone()).or_default();
            for (name, def) in fns {
                let key = crate::escape::imported_key(module, name);
                declares.insert(name.clone(), key.clone());
                modules.module_of.insert(key.clone(), module.clone());
                modules
                    .imported
                    .entry(name.clone())
                    .and_modify(|k| *k = None)
                    .or_insert(Some(key.clone()));
                defs.insert(key, def.clone());
            }
        }

        // A model declared in this module is walked here; an imported one in
        // the module that declares it.
        let local_models: std::collections::HashSet<String> = stmts
            .iter()
            .filter_map(|&s| model_def_from_stmt(&self.arena, s))
            .map(|md| self.resolve_sym(md.name).to_string())
            .collect();
        for (model, methods) in &self.models.model_method_bodies {
            let module = imported
                .model_modules
                .get(model)
                .filter(|_| !local_models.contains(model));
            for (method, def) in methods {
                let key = crate::escape::method_key(model, method);
                if let Some(module) = module {
                    modules.module_of.insert(key.clone(), module.clone());
                }
                defs.insert(key, def.clone());
            }
        }

        let interner = self.interner;
        let resolve = |sym: nsl_ast::Symbol| {
            interner.resolve(sym.0).unwrap_or("<unknown>").to_string()
        };
        let receiver = |arena: &AstArena, object: ExprId| {
            use crate::escape::Receiver;
            use nsl_semantic::types::Type;
            let mut ty = self.node_type(arena.expr_id(object)).strip_borrow();
            while let Type::Optional(inner) = ty {
                ty = inner.strip_borrow();
            }
            match ty {
                Type::Model { name, .. } => Receiver::Model(resolve(*name)),
                Type::Struct { .. } => Receiver::Struct,
                Type::Unknown | Type::Error => Receiver::Unknown,
                _ => Receiver::Other,
            }
        };
        let arena_for = |key: &str| -> &AstArena {
            if let Some(module) = modules.module_of.get(key) {
                return imported.arena_for_module(module, &self.arena);
            }
            if let Some((model, _)) = key.split_once("::") {
                return self.model_arena(model);
            }
            &self.arena
        };
        let proofs = self.proofs(stmts, &modules, &local_defs, &local_models);
        self.escape = crate::escape::EscapeAnalysis::analyze_with_proofs(
            &defs, &arena_for, &modules, &proofs, &receiver, &resolve,
        );
        // After it: what a loop body keeps of the loop's names asks it.
        let nested = nested_function_names(&self.arena, stmts);
        self.registry.nested_fns = nested
            .into_iter()
            .map(|name| self.resolve_sym(name).to_string())
            .collect();
        self.build_stored_refs(stmts, &local_defs);
        // After the stored refs: an argument a function keeps is kept.
        self.find_lent_calls(stmts);
        // After the lent calls: which of them a caller claims.
        self.find_releasing(stmts);
        self.find_call_facts(stmts);

        if std::env::var("NSL_DEBUG_ESCAPE").as_deref() == Ok("1") {
            nsl_log::nsl_log!(INFO, "escape", "[escape] analysed {} functions/methods", self.escape.len());
            for (k, info) in self.escape.iter() {
                nsl_log::nsl_log!(INFO, "escape", 
                    "[escape]   {k}: offset={} escapes={:?}",
                    info.arg_offset, info.param_escapes
                );
            }
            for (k, reads) in &proofs.imported {
                nsl_log::nsl_log!(INFO, "escape", "[escape]   {k}: proven by its module {reads:?}");
            }
            for k in &proofs.export {
                if let Some(reads) = self.escape.proven_for_export(k) {
                    nsl_log::nsl_log!(INFO, "escape", "[escape]   {k}: proven for export {reads:?}");
                }
            }
        }
    }

    /// The functions and methods of `stmts` whose [`crate::OwnershipFacts`]
    /// later modules get, by their keys: called as written and not decorated.
    /// Call after `build_new_returns`.
    fn listed_defs(&self, stmts: &[StmtId]) -> Vec<(String, nsl_ast::decl::FnDef)> {
        let mut listed = Vec::new();
        let mut list = |key: String, def: nsl_ast::decl::FnDef| {
            if self.plain_functions.contains(&key) {
                listed.push((key, def));
            }
        };
        // A decorated function, model or method is left out.
        for &stmt in stmts {
            match self.arena.stmt_kind(stmt) {
                StmtKind::FnDef(def) => list(self.resolve_sym(def.name).to_string(), def.clone()),
                StmtKind::ModelDef(md) => {
                    let model = self.resolve_sym(md.name);
                    for member in self.arena.model_members(md.members) {
                        if let ModelMember::Method(def, decorators) = member
                            && decorators.is_empty()
                        {
                            let method = self.resolve_sym(def.name);
                            list(crate::escape::method_key(model, method), def.clone());
                        }
                    }
                }
                _ => {}
            }
        }
        listed
    }

    /// An adapter rewrites the body of the model it targets.
    fn adapts(&self, model: &str) -> bool {
        self.bus
            .adapter_sites()
            .iter()
            .any(|site| site.target_model == model)
    }

    /// What the escape analysis takes from the compiles of earlier modules,
    /// and which keys it is to prove for later ones; see
    /// [`crate::escape::Proofs`]. A function this module declares, an adapted
    /// model, and a name a variable of this module may shadow take nothing
    /// (`plain_functions` leaves them out).
    fn proofs(
        &self,
        stmts: &[StmtId],
        modules: &crate::escape::Modules,
        local_defs: &std::collections::HashMap<String, nsl_ast::decl::FnDef>,
        local_models: &std::collections::HashSet<String>,
    ) -> crate::escape::Proofs {
        let mut proofs = crate::escape::Proofs::default();
        if !self.facts_apply() {
            return proofs;
        }
        let imported = &self.compile_options.imported_model.functions;
        let facts = &imported.facts;
        proofs.own.extend(local_defs.keys().cloned());
        // The facts of `name`, which this compile reaches by `key`, where its
        // def takes `count` arguments.
        let mut take = |key: String, name: &str, count: Option<usize>| {
            if let Some(reads) = facts.proven.get(name)
                && count.is_none_or(|count| reads.len() == count)
            {
                proofs.imported.insert(key.clone(), reads.clone());
            }
            if let Some(reads) = facts.only_reads.get(name) {
                proofs.refuted.insert(key, reads.clone());
            }
        };
        let resolve = |sym: nsl_ast::Symbol| self.resolve_sym(sym).to_string();
        let mut own_methods = Vec::new();
        for (model, methods) in &self.models.model_method_bodies {
            let arena = self.model_arena(model);
            for (method, def) in methods {
                let key = crate::escape::method_key(model, method);
                if local_models.contains(model) {
                    own_methods.push(key);
                } else if !self.adapts(model) && self.plain_functions.contains(&key) {
                    let receiver = crate::escape::has_self_param(arena, &key, def, &resolve);
                    let count = def.params.len() - usize::from(receiver);
                    take(key.clone(), &key, Some(count));
                }
            }
        }
        for (module, fns) in &imported.by_module {
            for (name, def) in fns {
                if self.plain_functions.contains(name) && !local_defs.contains_key(name) {
                    let key = crate::escape::imported_key(module, name);
                    take(key, name, Some(def.params.len()));
                }
            }
        }
        // The bare name a call written here reaches the function by, with a
        // body of it or without: only where codegen calls that function.
        for name in facts.only_reads.keys().filter(|key| !key.contains("::")) {
            if self.registry.functions.contains_key(name)
                && !local_defs.contains_key(name)
                && !self.types.struct_layouts.contains_key(name)
                && modules.imported.get(name) != Some(&None)
                && self.plain_functions.contains(name)
            {
                take(name.clone(), name, None);
            }
        }
        proofs.own.extend(own_methods);
        // None from a module whose bodies an adapter rewrites.
        if self.compile_options.imported_model.facts_out.is_some()
            && self.bus.adapter_sites().is_empty()
        {
            proofs.export = self.listed_defs(stmts).into_iter().map(|(key, _)| key).collect();
        }
        proofs
    }

    /// Which functions and methods hand back only new tensors; see
    /// [`crate::new_tensors`].
    fn build_new_returns(&mut self, stmts: &[StmtId]) {
        type Bodies = std::collections::HashMap<String, Option<Vec<String>>>;
        // Two bodies under one key: neither is known to be the one called.
        fn add(bodies: &mut Bodies, key: String, needs: Option<Vec<String>>) {
            bodies
                .entry(key)
                .and_modify(|seen| *seen = None)
                .or_insert(needs);
        }
        let mut bodies = Bodies::new();
        // The bodies to read the returned tuples of, once it is known which
        // calls are as written; `None` for a key that two have.
        let mut tuple_bodies = std::collections::HashMap::new();
        // The bodies that can be read for `handle_returns`; `None` for a key
        // that two have.
        let mut plain_bodies = std::collections::HashMap::new();
        let mut local_models = std::collections::HashSet::new();
        // The functions and methods of this module that are called as written,
        // for `plain_functions`. `@no_grad` changes nothing about the call.
        let mut as_written = std::collections::HashSet::new();
        let only_no_grad = |decorators: DecoratorSlice| {
            self.arena
                .decorators(decorators)
                .iter()
                .all(|d| matches!(self.arena.symbols(d.name), [name] if self.resolve_sym(*name) == "no_grad"))
        };
        // An adapter rewrites the body of the model it targets.
        let adapted = |model: &str| {
            self.bus
                .adapter_sites()
                .iter()
                .any(|site| site.target_model == model)
        };
        for &stmt in stmts {
            let (stmt, decorated, unchanged) = match *self.arena.stmt_kind(stmt) {
                StmtKind::Decorated { stmt, decorators } => {
                    (stmt, true, only_no_grad(decorators))
                }
                _ => (stmt, false, true),
            };
            match self.arena.stmt_kind(stmt) {
                StmtKind::FnDef(def) => {
                    let def = def.clone();
                    let needs = if decorated { None } else { self.new_return_needs(&def) };
                    let key = self.resolve_sym(def.name).to_string();
                    if unchanged {
                        as_written.insert(key.clone());
                    }
                    tuple_bodies
                        .entry(key.clone())
                        .and_modify(|seen| *seen = None)
                        .or_insert(unchanged.then_some(def.clone()));
                    plain_bodies
                        .entry(key.clone())
                        .and_modify(|seen| *seen = None)
                        .or_insert((!decorated).then_some(def));
                    add(&mut bodies, key, needs);
                }
                StmtKind::ModelDef(md) => {
                    let model = self.resolve_sym(md.name).to_string();
                    for member in self.arena.model_members(md.members) {
                        if let ModelMember::Method(def, decorators) = member {
                            let plain = !decorated && !adapted(&model) && decorators.is_empty();
                            let needs = if plain { self.new_return_needs(def) } else { None };
                            let method = self.resolve_sym(def.name);
                            let key = crate::escape::method_key(&model, method);
                            let unchanged =
                                !decorated && !adapted(&model) && only_no_grad(*decorators);
                            if unchanged {
                                as_written.insert(key.clone());
                            }
                            tuple_bodies
                                .entry(key.clone())
                                .and_modify(|seen| *seen = None)
                                .or_insert(unchanged.then_some(def.clone()));
                            plain_bodies
                                .entry(key.clone())
                                .and_modify(|seen| *seen = None)
                                .or_insert(plain.then_some(def.clone()));
                            add(&mut bodies, key, needs);
                        }
                    }
                    local_models.insert(model);
                }
                _ => {}
            }
        }
        let declared = &self.compile_options.imported_model.functions.declared_names;
        // A name any module declares is taken for that, not the builtin.
        let is_function =
            |name: &str| self.registry.functions.contains_key(name) || declared.contains(name);
        for (model, methods) in &self.models.model_method_bodies {
            if local_models.contains(model) || adapted(model) {
                continue;
            }
            let model_arena = self.model_arena(model);
            for (method, def) in methods {
                let needs = self.imported_new_return_needs(model_arena, def, &is_function);
                add(&mut bodies, crate::escape::method_key(model, method), needs);
            }
        }
        // What other modules' compiles proved of theirs, which had the types:
        // it replaces what an imported body shows without them. This
        // module's own definitions, an adapted model, and a name a variable
        // of this module may shadow are judged here alone.
        if self.facts_apply() {
            let facts = &self.compile_options.imported_model.functions.facts;
            let bound: std::collections::HashSet<&str> = bound_anywhere(&self.arena, stmts)
                .into_iter()
                .map(|name| self.resolve_sym(name))
                .collect();
            let usable = |key: &str| {
                let name = key.split('#').next().unwrap_or(key);
                !plain_bodies.contains_key(name)
                    && match name.split_once("::") {
                        Some((model, _)) => !local_models.contains(model) && !adapted(model),
                        None => !bound.contains(name),
                    }
            };
            as_written.extend(facts.only_reads.keys().filter(|key| usable(key)).cloned());
            // Of what they list, also where they found the result not new.
            for key in facts.only_reads.keys().filter(|key| usable(key)) {
                bodies.remove(key);
            }
            for key in facts.new_returns.iter().filter(|key| usable(key)) {
                bodies.insert(key.clone(), Some(Vec::new()));
            }
        }
        // A function declared inside another takes the name where it is called.
        for name in nested_function_names(&self.arena, stmts) {
            let name = self.resolve_sym(name).to_string();
            as_written.remove(&name);
            plain_bodies.remove(&name);
            tuple_bodies.remove(&name);
            bodies.insert(name, None);
        }
        self.plain_functions = as_written;
        // The position `i` of the tuple `key` returns is under `key#i`.
        for (key, def) in tuple_bodies {
            let positions = def.and_then(|def| self.tuple_return_needs(&def));
            for (i, needs) in positions.into_iter().flatten().enumerate() {
                add(&mut bodies, format!("{key}#{i}"), needs);
            }
        }
        self.new_returns = crate::new_tensors::new_returns(bodies);
        let handles = plain_bodies
            .into_iter()
            .filter(|(_, def)| def.is_some_and(|def| self.returns_handles(&def)))
            .map(|(key, _)| key);
        self.handle_returns = self.new_returns.iter().cloned().chain(handles).collect();
    }

    /// Whether [`crate::OwnershipFacts`] are made and used. Under these,
    /// arguments and results move by other rules.
    fn facts_apply(&self) -> bool {
        !(self.features.linear_types_enabled || self.features.source_ad_enabled)
    }

    /// What this compile proved of the functions and methods `stmts` define,
    /// for the modules compiled after it. Call after the escape analysis.
    pub(crate) fn ownership_facts(&self, stmts: &[StmtId]) -> crate::OwnershipFacts {
        let mut facts = crate::OwnershipFacts::default();
        // With a nested function of a builtin's name no verdict is trusted.
        if !self.facts_apply() || self.escape.judges_nested_fns() {
            return facts;
        }
        for (key, def) in self.listed_defs(stmts) {
            let proven = self.escape.proven_for_export(&key);
            // What is proven for export is read by the rules for slots too.
            let reads = (0..def.params.len())
                .map(|i| {
                    self.escape.param_only_reads(&key, i)
                        || proven.and_then(|proven| proven.get(i)) == Some(&true)
                })
                .collect();
            if let Some(proven) = proven {
                facts.proven.insert(key.clone(), proven.to_vec());
            }
            facts.only_reads.insert(key, reads);
        }
        facts.new_returns = self
            .new_returns
            .iter()
            .filter(|key| facts.only_reads.contains_key(key.split('#').next().unwrap_or(key)))
            .cloned()
            .collect();
        facts
    }

    /// Whether the module that compiled `callee` found it only reads argument
    /// `index` too. True of a callee no facts list: then this compile's own
    /// judgement stands.
    pub(crate) fn library_reads(&self, callee: &str, index: usize) -> bool {
        let facts = &self.compile_options.imported_model.functions.facts;
        facts
            .only_reads
            .get(callee)
            .is_none_or(|reads| reads.get(index) == Some(&true))
    }

    /// Whether every `return` of `def` is a new tensor or the result of a
    /// tensor method that counts a reference, so that none hands on what a
    /// function value returned.
    fn returns_handles(&self, def: &nsl_ast::decl::FnDef) -> bool {
        struct Returns<'a, 'c> {
            compiler: &'a crate::compiler::Compiler<'c>,
            every: bool,
        }
        impl Visitor for Returns<'_, '_> {
            fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
                match arena.stmt_kind(stmt) {
                    StmtKind::Return(value) => {
                        self.every &= value.is_some_and(|value| {
                            self.compiler.node_type(arena.expr_id(value)).is_tensor()
                                && (self.compiler.expr_is_owning_tensor_method_call(value)
                                    || self.compiler.is_new_tensor(value))
                        });
                    }
                    StmtKind::FnDef(_) => self.every = false,
                    _ => walk_stmt(self, arena, stmt),
                }
            }
        }
        let mut returns = Returns { compiler: self, every: true };
        for &stmt in self.arena.stmts(def.body.stmts) {
            returns.visit_stmt(&self.arena, stmt);
        }
        returns.every && crate::new_tensors::always_returns(&self.arena, &def.body)
    }

    /// [`Compiler::new_return_needs`] for a method of an imported module,
    /// whose types are not known here: each `return` must be an operator or a
    /// builtin that makes a new tensor whatever it is given.
    fn imported_new_return_needs(
        &self,
        arena: &AstArena,
        def: &nsl_ast::decl::FnDef,
        is_function: &dyn Fn(&str) -> bool,
    ) -> Option<Vec<String>> {
        struct Returns<'a> {
            values: crate::new_tensors::Values<'a>,
            rests: crate::new_tensors::Rests,
            every: bool,
        }
        impl Visitor for Returns<'_> {
            fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
                match arena.stmt_kind(stmt) {
                    StmtKind::Return(value) => {
                        self.every &= value
                            .is_some_and(|value| self.values.is_new(arena, value, &mut self.rests));
                    }
                    StmtKind::FnDef(_) => self.every = false,
                    _ => walk_stmt(self, arena, stmt),
                }
            }
        }
        if !crate::new_tensors::always_returns(arena, &def.body) {
            return None;
        }
        let name = |sym: nsl_ast::Symbol| self.resolve_sym(sym).to_string();
        let mut returns = Returns {
            values: crate::new_tensors::Values {
                node_type: None,
                name: &name,
                is_function,
            },
            rests: Default::default(),
            every: true,
        };
        for &stmt in arena.stmts(def.body.stmts) {
            returns.visit_stmt(arena, stmt);
        }
        // A callee the body binds is not the builtin of its name.
        let bound = crate::escape::bound_names(arena, &def.body);
        let params = arena.params(def.params);
        let shadowed = returns.rests.names.iter().any(|name| {
            bound.contains(name) || params.iter().any(|param| param.name == *name)
        });
        (returns.every && !shadowed && returns.rests.functions.is_empty()).then(Vec::new)
    }

    /// Which stores need a reference of their own; see
    /// [`crate::stored_refs`].
    fn build_stored_refs(
        &mut self,
        stmts: &[StmtId],
        functions: &std::collections::HashMap<String, nsl_ast::decl::FnDef>,
    ) {
        let models: Vec<nsl_ast::decl::ModelDef> =
            stmts.iter().filter_map(|&s| model_def_from_stmt(&self.arena, s)).collect();
        let local_models: std::collections::HashSet<String> = models
            .iter()
            .map(|md| self.resolve_sym(md.name).to_string())
            .collect();
        let mut local: std::collections::HashMap<String, &nsl_ast::decl::FnDef> =
            functions.iter().map(|(name, def)| (name.clone(), def)).collect();
        let mut imported = std::collections::HashMap::new();
        let mut imported_arenas: std::collections::HashMap<String, &AstArena> =
            std::collections::HashMap::new();
        for (model, methods) in &self.models.model_method_bodies {
            let model_arena = self.model_arena(model);
            for (method, def) in methods {
                let key = crate::escape::method_key(model, method);
                if local_models.contains(model) {
                    local.insert(key, def);
                } else {
                    imported_arenas.insert(key.clone(), model_arena);
                    imported.insert(key, def);
                }
            }
        }
        // A function of an imported module, when one module declares the
        // name and this one does not.
        let mut declared_twice = std::collections::HashSet::new();
        let imp = &self.compile_options.imported_model.functions;
        for (mod_name, fns) in &imp.by_module {
            let mod_arena = imp.arena_for_module(mod_name, &self.arena);
            for (name, def) in fns {
                if !local.contains_key(name) {
                    imported_arenas.insert(name.clone(), mod_arena);
                    if imported.insert(name.clone(), def).is_some() {
                        declared_twice.insert(name.clone());
                    }
                }
            }
        }
        imported.retain(|name, _| !declared_twice.contains(name));

        let interner = self.interner;
        let resolve = |sym: nsl_ast::Symbol| {
            interner.resolve(sym.0).unwrap_or("<unknown>").to_string()
        };
        let untaken = |arena: &AstArena, patterns: &[PatternId], value: ExprId| {
            let mut leaves = Vec::new();
            let ty = Some(self.node_type(arena.expr_id(value)));
            crate::tuple_ownership::pattern_leaves_in(arena, self, patterns, ty, &mut leaves);
            leaves
                .into_iter()
                .filter(|(.., ty)| !ty.as_ref().is_some_and(nsl_semantic::types::Type::is_tensor))
                .map(|(name, ..)| name)
                .collect()
        };
        let reads_tuple_tensor =
            |arena: &AstArena, value: ExprId| self.reads_tuple_tensor(arena, value);
        let is_tensor =
            |arena: &AstArena, value: ExprId| self.node_type(arena.expr_id(value)).is_tensor();
        let holds_no_tensor = |arena: &AstArena, value: ExprId| {
            holds_no_tensor(self.node_type(arena.expr_id(value)))
        };
        let is_container =
            |arena: &AstArena, value: ExprId| is_container(self.node_type(arena.expr_id(value)));
        let lists_containers = |arena: &AstArena, value: ExprId| {
            lists_containers(self.node_type(arena.expr_id(value)))
        };
        let declares_tensor = |arena: &AstArena, declared: Option<nsl_ast::TypeExprId>| {
            self.declares_tensor(arena, declared)
        };
        let is_model = |arena: &AstArena, object: ExprId| {
            match self.node_type(arena.expr_id(object)).strip_borrow() {
                Type::Model { .. } => true,
                // The types of an imported body are not known here.
                Type::Unknown => matches!(arena.expr_kind(object), ExprKind::SelfRef),
                _ => false,
            }
        };
        let lends_elements = |arena: &AstArena, value: ExprId| {
            use nsl_semantic::types::Type;
            let ty = self.node_type(arena.expr_id(value));
            !matches!(ty.strip_borrow(), Type::Dict(..) | Type::Str) && !ty.is_tensor()
        };
        let keeps = |arena: &AstArena,
                     is_local: &dyn Fn(nsl_ast::Symbol) -> bool,
                     name: nsl_ast::Symbol,
                     body: &nsl_ast::stmt::Block| {
            self.body_may_keep(arena, is_local, name, body)
        };
        let arena_for = |key: &str| -> &AstArena {
            imported_arenas.get(key).copied().unwrap_or(&self.arena)
        };
        let program = crate::stored_refs::Program {
            local_arena: &self.arena,
            imported_arena: &arena_for,
            local,
            imported,
            stmts,
            models,
            constructors: self.types.struct_layouts.keys().cloned().collect(),
            stored_elsewhere: &self.compile_options.imported_model.stored_fields,
            handle_returns: &self.handle_returns,
            types: crate::stored_refs::Types {
                untaken: &untaken,
                reads_tuple_tensor: &reads_tuple_tensor,
                is_tensor: &is_tensor,
                holds_no_tensor: &holds_no_tensor,
                is_container: &is_container,
                lists_containers: &lists_containers,
                declares_tensor: &declares_tensor,
                is_model: &is_model,
                lends_elements: &lends_elements,
                keeps: &keeps,
            },
        };
        let refs = crate::stored_refs::StoredRefs::analyze(program, &resolve);
        self.stored_refs = refs;
        self.stored_refs
            .also_reassigned(&self.compile_options.imported_model.functions.stored_fields);
        // Under linear types a use gives the reference up: nothing is
        // released on rebinding.
        if self.features.linear_types_enabled {
            self.stored_refs.forget_bindings();
        }
    }

    // ── Pass 2: Compile function bodies ─────────────────────────────

    pub fn compile_user_functions(&mut self, stmts: &[StmtId]) -> Result<(), CodegenError> {
        self.compile_user_functions_selective(stmts, None, None, true)
    }

    /// Compile user functions selectively for per-definition incremental object
    /// generation:
    /// - When `only_fn` is `Some(name)`, only compiles `FnDef` matching `name`.
    /// - When `skip_fns` is `Some(set)`, skips compiling `FnDef`s in `set`.
    /// - When `compile_structs_and_models` is false, omits struct/model
    ///   constructors and methods (emitted in the companion harness object).
    pub fn compile_user_functions_selective(
        &mut self,
        stmts: &[StmtId],
        skip_fns: Option<&std::collections::HashSet<String>>,
        only_fn: Option<&str>,
        compile_structs_and_models: bool,
    ) -> Result<(), CodegenError> {
        // Interprocedural escape facts must exist before the first body is
        // lowered — call sites consult them for callees not yet compiled.
        if self.escape.is_empty() {
            self.build_escape_analysis(stmts);
        }

        // `first_moment_dtype="bf16"` anywhere in the program, recorded
        // before the first train block lowers: one inside a function lowers
        // here, before `main` emits the execution fingerprint that must
        // carry it (see the field doc).
        let first_moment_bf16 = crate::stmt_train::contract::program_requests_bf16_first_moment(
            &self.arena,
            stmts,
            &|sym| self.resolve_sym(sym).to_string(),
        );
        self.features.program_first_moment_bf16 |= first_moment_bf16;

        // The bodies source AD may inline (see the field doc). Recorded
        // here because this runs before any statement of the module body
        // -- and so before any train/distill/grad block -- is lowered.
        self.free_fn_bodies = stmts
            .iter()
            .filter_map(|&s| match self.arena.stmt_kind(s) {
                StmtKind::FnDef(fn_def) => {
                    Some((self.resolve_sym(fn_def.name).to_string(), fn_def.clone()))
                }
                _ => None,
            })
            .collect();

        self.registry.new_closure_fns = stmts
            .iter()
            .filter_map(|&s| match self.arena.stmt_kind(s) {
                StmtKind::FnDef(def)
                    if crate::closure::returns_new_closures(&self.arena, &def.body) =>
                {
                    Some(self.resolve_sym(def.name).to_string())
                }
                _ => None,
            })
            .collect();

        let fn_defs: Vec<_> = stmts
            .iter()
            .filter_map(|&s| match self.arena.stmt_kind(s) {
                StmtKind::FnDef(fn_def) => Some(fn_def.clone()),
                StmtKind::Decorated { stmt, .. } => {
                    if let StmtKind::FnDef(fn_def) = self.arena.stmt_kind(*stmt) {
                        Some(fn_def.clone())
                    } else {
                        None
                    }
                }
                _ => None,
            })
            .collect();

        for fn_def in &fn_defs {
            let fn_name = self.resolve_sym(fn_def.name);
            if let Some(only) = only_fn
                && fn_name != only
            {
                continue;
            }
            if let Some(skip) = skip_fns
                && skip.contains(fn_name)
            {
                continue;
            }
            self.compile_fn_def(fn_def)?;
        }

        if compile_structs_and_models {
            #[allow(clippy::type_complexity)]
            let layouts: Vec<(String, Vec<(cl_types::Type, usize)>, usize)> = self
                .types
                .struct_layouts
                .iter()
                .filter(|(name, _)| {
                    !self.models.model_methods.contains_key(*name)
                        && !self.models.imported_model_names.contains(*name)
                })
                .map(|(name, layout)| {
                    let fields: Vec<_> = layout
                        .fields
                        .iter()
                        .map(|f| (f.cl_type, f.offset))
                        .collect();
                    (name.clone(), fields, layout.total_size)
                })
                .collect();

            for (name, fields, total_size) in &layouts {
                self.compile_struct_constructor(name, fields, *total_size)?;
            }

            // Compile model constructors and methods
            let model_defs: Vec<_> = stmts
                .iter()
                .filter_map(|&s| model_def_from_stmt(&self.arena, s))
                .collect();
            for md in &model_defs {
                self.compile_model_constructor(md)?;
            }
            self.compile_model_methods(stmts)?;
            // M62 Task 6: define bodies for @export model method impls using
            // WeightPtrsArray self-resolution (weight-pointer array, not struct ptr).
            self.compile_export_model_methods(stmts)?;
        } else {
            #[allow(clippy::type_complexity)]
            let layouts: Vec<(String, Vec<(cl_types::Type, usize)>, usize)> = self
                .types
                .struct_layouts
                .iter()
                .filter(|(name, _)| {
                    self.registry
                        .functions
                        .get(*name)
                        .is_some_and(|(func_id, _)| {
                            self.module.declarations().get_function_decl(*func_id).linkage
                                != cranelift_module::Linkage::Import
                        })
                        && !self.models.model_methods.contains_key(*name)
                        && !self.models.imported_model_names.contains(*name)
                })
                .map(|(name, layout)| {
                    let fields: Vec<_> = layout
                        .fields
                        .iter()
                        .map(|f| (f.cl_type, f.offset))
                        .collect();
                    (name.clone(), fields, layout.total_size)
                })
                .collect();
            for (name, fields, total_size) in &layouts {
                self.compile_struct_constructor(name, fields, *total_size)?;
            }
        }

        self.compile_pending_lambdas()?;
        Ok(())
    }

    /// Compile all pending lambda bodies. Drains in a loop to handle nested lambdas.
    pub fn compile_pending_lambdas(&mut self) -> Result<(), CodegenError> {
        while !self.registry.pending_lambdas.is_empty() {
            let lambdas: Vec<PendingLambda> = std::mem::take(&mut self.registry.pending_lambdas);
            for lambda in lambdas {
                self.compile_lambda_body(&lambda)?;
            }
        }
        Ok(())
    }

    fn compile_struct_constructor(
        &mut self,
        name: &str,
        fields: &[(cl_types::Type, usize)],
        total_size: usize,
    ) -> Result<(), CodegenError> {
        let (func_id, sig) = self.registry.functions[name].clone();
        let mut ctx = Context::for_function(Function::with_name_signature(
            UserFuncName::user(0, self.next_func_index()),
            sig.clone(),
        ));
        let mut fn_builder_ctx = FunctionBuilderContext::new();

        {
            let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fn_builder_ctx);
            let entry = builder.create_block();
            builder.append_block_params_for_function_params(entry);
            builder.switch_to_block(entry);
            builder.seal_block(entry);

            let alloc_id = self.registry.runtime_fns["nsl_alloc"].0;
            let alloc_ref = self.module.declare_func_in_func(alloc_id, builder.func);
            let size_val = builder.ins().iconst(cl_types::I64, total_size as i64);
            let call = builder.ins().call(alloc_ref, &[size_val]);
            let ptr = builder.inst_results(call)[0];

            for (i, (_cl_type, offset)) in fields.iter().enumerate() {
                let param_val = builder.block_params(entry)[i];
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), param_val, ptr, *offset as i32);
            }

            builder.ins().return_(&[ptr]);
            builder.finalize(self.module.target_config());
        }

        self.record_ir(format_args!("struct ctor '{name}'"), &ctx.func);

        self.module
            .define_function(func_id, &mut ctx)
            .map_err(|e| {
                CodegenError::new(format!("failed to define struct ctor '{name}': {e}"))
            })?;
        Ok(())
    }

    /// Compile `init`, the initializer of a model field or of one element of a
    /// `[T; N]` field, and store it where `slot` says, as an object and an
    /// offset into it.
    fn store_initializer(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        md: &nsl_ast::decl::ModelDef,
        init: ExprId,
        cl_type: cranelift_codegen::ir::Type,
        slot: impl FnOnce(&mut FunctionBuilder) -> (Value, i64),
    ) -> Result<(), CodegenError> {
        // What the initializer reads is held until the slot has its own
        // reference.
        let mark = self.begin_value_holds(state);
        let val = self.compile_expr(builder, state, init)?;
        let val = self.coerce(builder, val, cl_type);
        let (object, offset) = slot(builder);
        builder
            .ins()
            .store(MemFlagsData::trusted(), val, object, offset as i32);
        self.keep_initializer(builder, state, md, init, (object, offset), val)?;
        self.free_initializer_temporaries(builder, state, init, val)?;
        self.end_value_holds(builder, state, mark)
    }

    /// The slot at `object + offset` was initialized with `val`, the value of
    /// `init`. A tensor read from another field gets a reference of this
    /// slot's own, as `self.f = other.f` would give it. One taken from a list,
    /// or picked by an `if`, is lent: nothing counts it, so whoever releases
    /// it must not. A parameter's is the caller's to keep.
    fn keep_initializer(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        md: &nsl_ast::decl::ModelDef,
        init: ExprId,
        (object, offset): (Value, i64),
        val: Value,
    ) -> Result<(), CodegenError> {
        let ty = self.node_type(self.arena.expr_id(init));
        let tensor = ty.is_tensor()
            || matches!(ty, Type::Optional(inner) if inner.is_tensor());
        if !tensor
            || builder.func.dfg.value_type(val) != cl_types::I64
            || self.hands_over_reference(state, init)
        {
            return Ok(());
        }
        let unp = unparen(&self.arena, init);
        match *self.arena.expr_kind(unp) {
            ExprKind::MemberAccess { .. } => {
                // 1 retains; see `nsl_tensor_slot_hold`.
                let slot = builder.ins().iadd_imm_s(object, offset);
                let how = builder.ins().iconst(cl_types::I8, 1);
                self.compile_call_by_name(builder, "nsl_tensor_slot_hold", &[slot, val, how])?;
            }
            ExprKind::Ident(name) if self.arena.params(md.params).iter().any(|p| p.name == name) => {}
            _ => {
                self.compile_call_by_name(builder, "nsl_tensor_lend_uncounted", &[val])?;
            }
        }
        Ok(())
    }

    /// Whether `init` hands a tensor that may be one of its temporaries to a
    /// user's function, constructor or method, or to a function value. What
    /// is called can keep it with no reference of its own (`w: Tensor =
    /// [x][0]`), also inside what it returns, where no test of the stored
    /// value sees it. Builtins and tensor methods keep none.
    fn may_keep_a_temporary(&self, state: &FuncState, init: ExprId) -> bool {
        struct Handed<'a, 'c> {
            compiler: &'a Compiler<'c>,
            state: &'a FuncState,
            found: bool,
        }
        impl Handed<'_, '_> {
            fn builtin(&self, arena: &AstArena, callee: ExprId) -> bool {
                let u = unparen(arena, callee);
                match arena.expr_kind(u) {
                    ExprKind::Ident(name) => {
                        let text = self.compiler.resolve_sym(*name);
                        builtin_returns_owned_ref(text)
                            && !self.compiler.registry.functions.contains_key(text)
                            && !self.state.variables.contains_key(name)
                    }
                    ExprKind::MemberAccess { object, .. } => {
                        self.compiler.node_type(arena.expr_id(*object)).is_tensor()
                    }
                    _ => false,
                }
            }

            fn hand(&mut self, arena: &AstArena, callee: ExprId, args: &[ExprId]) {
                if self.builtin(arena, callee) {
                    return;
                }
                for &arg in args {
                    let u = unparen(arena, arg);
                    self.found |= !matches!(arena.expr_kind(u), ExprKind::Ident(_))
                        && !holds_no_tensor(self.compiler.node_type(arena.expr_id(arg)));
                }
            }

            fn keep(&mut self, arena: &AstArena, elements: &[ExprId]) {
                for &element in elements {
                    let ty = self.compiler.node_type(arena.expr_id(element));
                    let u = unparen(arena, element);
                    self.found |= !matches!(
                        arena.expr_kind(u),
                        ExprKind::Ident(_)
                            | ExprKind::ListLiteral(_)
                            | ExprKind::TupleLiteral(_)
                            | ExprKind::DictLiteral(_)
                    ) && !ty.is_tensor()
                        && !holds_no_tensor(ty);
                }
            }
        }
        impl Visitor for Handed<'_, '_> {
            fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
                match *arena.expr_kind(expr) {
                    ExprKind::Call { callee, args } => {
                        let vals: Vec<ExprId> =
                            arena.args(args).iter().map(|arg| arg.value).collect();
                        self.hand(arena, callee, &vals);
                    }
                    // `x |> f(y)` is `f(x, y)`.
                    ExprKind::Pipe { left, right } => {
                        let (callee, mut vals) = match *arena.expr_kind(right) {
                            ExprKind::Call { callee, args } => (
                                callee,
                                arena.args(args).iter().map(|a| a.value).collect::<Vec<_>>(),
                            ),
                            _ => (right, Vec::new()),
                        };
                        vals.insert(0, left);
                        self.hand(arena, callee, &vals);
                    }
                    // Its statements can do anything.
                    ExprKind::BlockExpr(_) => self.found = true,
                    ExprKind::ListLiteral(items) | ExprKind::TupleLiteral(items) => {
                        self.keep(arena, arena.exprs(items));
                    }
                    ExprKind::DictLiteral(entries) => {
                        let vals: Vec<ExprId> =
                            arena.pair_exprs(entries).iter().map(|&(_, v)| v).collect();
                        self.keep(arena, &vals);
                    }
                    ExprKind::ListComp { element, .. } => {
                        self.keep(arena, &[element]);
                    }
                    _ => {}
                }
                walk_expr(self, arena, expr);
            }
        }
        let mut handed = Handed {
            compiler: self,
            state,
            found: false,
        };
        handed.visit_expr(&self.arena, init);
        handed.found
    }

    fn free_initializer_temporaries(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        init: ExprId,
        val: Value,
    ) -> Result<(), CodegenError> {
        if self.may_keep_a_temporary(state, init) {
            // Forgotten, so that a later field does not release them either.
            state.cleanup.tensor_temporaries.clear();
            return Ok(());
        }
        if builder.func.dfg.value_type(val) == cl_types::I64
            && !self.hands_over_reference(state, init)
        {
            for temp in &mut state.cleanup.tensor_temporaries {
                if *temp != val {
                    let stored = builder.ins().icmp(IntCC::Equal, *temp, val);
                    let zero = builder.ins().iconst(cl_types::I64, 0);
                    // Releasing 0 does nothing.
                    *temp = builder.ins().select(stored, zero, *temp);
                }
            }
        }
        self.free_tensor_temporaries(builder, state, Some(val));
        Ok(())
    }

    fn compile_model_constructor(
        &mut self,
        md: &nsl_ast::decl::ModelDef,
    ) -> Result<(), CodegenError> {
        let model_name = self.resolve_sym(md.name).to_string();
        let (func_id, sig) = self.registry.functions[&model_name].clone();

        let mut ctx = Context::for_function(Function::with_name_signature(
            UserFuncName::user(0, self.next_func_index()),
            sig.clone(),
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

            // Bind constructor params as variables
            for (i, param) in self.arena.params(md.params).iter().enumerate() {
                let param_val = builder.block_params(entry)[i];
                let cl_type = if i < sig.params.len() {
                    sig.params[i].value_type
                } else {
                    cl_types::I64
                };
                let var = builder.declare_var(cl_type);
                builder.def_var(var, param_val);
                state.variables.insert(param.name, (var, cl_type));
                state.param_symbols.insert(param.name);
            }

            // Allocate model memory
            let layout = self.types.struct_layouts.get(&model_name).cloned();
            let total_size = layout.as_ref().map(|l| l.total_size).unwrap_or(0);
            let alloc_size = total_size.max(8) as i64;

            let alloc_id = self.registry.runtime_fns["nsl_alloc"].0;
            let alloc_ref = self.module.declare_func_in_func(alloc_id, builder.func);
            let size_val = builder.ins().iconst(cl_types::I64, alloc_size);
            let call = builder.ins().call(alloc_ref, &[size_val]);
            let ptr = builder.inst_results(call)[0];

            // Initialize fields
            if let Some(ref layout) = layout {
                let field_info: Vec<_> = layout
                    .fields
                    .iter()
                    .map(|f| (f.name.clone(), f.cl_type, f.offset))
                    .collect();
                let members_clone: Vec<_> = self.arena.model_members(md.members).to_vec();
                for member in &members_clone {
                    if let ModelMember::LayerDecl {
                        name,
                        init,
                        type_ann,
                        ..
                    } = member
                    {
                        let field_name = self.resolve_sym(*name).to_string();

                        // Check if this is a FixedArray field → generate init loop
                        if let nsl_ast::types::TypeExprKind::FixedArray { size, .. } =
                            *self.arena.type_kind(*type_ann)
                        {
                            let arr_size = size;
                            if let Some((_fname, _cl_type, field_offset)) =
                                field_info.iter().find(|(n, _, _)| *n == field_name)
                            {
                                let field_offset = *field_offset;
                                // `= [M(a), M(b)]`: element i is item i. The
                                // loop below would store the LIST in every
                                // slot, read back later as an `M`.
                                if let Some(init_expr) = *init
                                    && let ExprKind::ListLiteral(items) =
                                        *self.arena.expr_kind(init_expr)
                                {
                                    let items = self.arena.exprs(items).to_vec();
                                    if items.len() as i64 != arr_size {
                                        return Err(CodegenError::new(format!(
                                            "the list initialising `{field_name}` has {} \
                                             elements; the field holds {arr_size}",
                                            items.len()
                                        )));
                                    }
                                    for (i, item) in items.into_iter().enumerate() {
                                        let offset = (field_offset + i * 8) as i64;
                                        self.store_initializer(
                                            &mut builder, &mut state, md, item, cl_types::I64,
                                            |_| (ptr, offset),
                                        )?;
                                    }
                                    continue;
                                }
                                if let Some(init_expr) = *init {
                                    // Generate loop: for i in 0..arr_size, compile init, store at ptr+field_offset+i*8
                                    let counter_var = builder.declare_var(cl_types::I64);
                                    let zero = builder.ins().iconst(cl_types::I64, 0);
                                    builder.def_var(counter_var, zero);

                                    let loop_header = builder.create_block();
                                    let loop_body = builder.create_block();
                                    let loop_exit = builder.create_block();

                                    builder.ins().jump(loop_header, &[]);

                                    builder.switch_to_block(loop_header);
                                    state.current_block = Some(loop_header);
                                    let counter = builder.use_var(counter_var);
                                    let limit = builder.ins().iconst(cl_types::I64, arr_size);
                                    let cond = builder.ins().icmp(
                                        IntCC::SignedLessThan,
                                        counter,
                                        limit,
                                    );
                                    builder.ins().brif(cond, loop_body, &[], loop_exit, &[]);

                                    builder.switch_to_block(loop_body);
                                    builder.seal_block(loop_body);
                                    state.current_block = Some(loop_body);

                                    // Inside the body: what one element's
                                    // initializer made is released before the
                                    // next.
                                    self.store_initializer(
                                        &mut builder,
                                        &mut state,
                                        md,
                                        init_expr,
                                        cl_types::I64,
                                        |builder| {
                                            let counter = builder.use_var(counter_var);
                                            let eight = builder.ins().iconst(cl_types::I64, 8);
                                            let elem_off = builder.ins().imul(counter, eight);
                                            let base_off = builder
                                                .ins()
                                                .iconst(cl_types::I64, field_offset as i64);
                                            let total_off = builder.ins().iadd(base_off, elem_off);
                                            (builder.ins().iadd(ptr, total_off), 0)
                                        },
                                    )?;

                                    let next_counter = builder.use_var(counter_var);
                                    let one = builder.ins().iconst(cl_types::I64, 1);
                                    let next = builder.ins().iadd(next_counter, one);
                                    builder.def_var(counter_var, next);
                                    builder.ins().jump(loop_header, &[]);

                                    builder.seal_block(loop_header);
                                    builder.switch_to_block(loop_exit);
                                    builder.seal_block(loop_exit);
                                    state.current_block = Some(loop_exit);
                                } else {
                                    // As for any other field with no
                                    // initializer: null, not whatever the
                                    // allocation held, which a train block
                                    // read as a model.
                                    let zero = builder.ins().iconst(cl_types::I64, 0);
                                    for i in 0..arr_size as usize {
                                        builder.ins().store(
                                            MemFlagsData::trusted(),
                                            zero,
                                            ptr,
                                            (field_offset + i * 8) as i32,
                                        );
                                    }
                                }
                            }
                            continue;
                        }

                        if let Some((_fname, cl_type, offset)) =
                            field_info.iter().find(|(n, _, _)| *n == field_name)
                        {
                            if let Some(init_expr) = *init {
                                let offset = *offset as i64;
                                self.store_initializer(
                                    &mut builder, &mut state, md, init_expr, *cl_type,
                                    |_| (ptr, offset),
                                )?;
                            } else {
                                // Store zero for uninitialized fields
                                let zero = if cl_type.is_float() {
                                    {
                                    let zero = builder.ins().f64const(0.0);
                                    self.coerce(&mut builder, zero, *cl_type)
                                }
                                } else {
                                    builder.ins().iconst(*cl_type, 0)
                                };
                                builder
                                    .ins()
                                    .store(MemFlagsData::trusted(), zero, ptr, *offset as i32);
                            }
                        }
                    }
                }
            }

            // `-w`: the fields the weights file names take its values, before
            // anything (the adapter tables below included) reads them.
            self.emit_weight_file_loads(&mut builder, ptr, &model_name)?;

            // WRGA: the adapter side-table. The pre-scan
            // (`wrga_prescan::prescan_adapter_sites_from_decorators`) runs
            // before any constructor is compiled, so the adapter sites are
            // known here: every instance gets its table now, after its fields
            // (the device reference) are initialised. A model no adapter
            // targets keeps a null slot.
            if let Some(layout) = self.types.struct_layouts.get(&model_name)
                && let Some(slot_off) = layout.adapter_sidetable_offset
            {
                let zero = builder.ins().iconst(cl_types::I64, 0);
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), zero, ptr, slot_off as i32);
                #[cfg(feature = "experimental-wrga")]
                crate::wrga_adapter_init::emit_adapter_init_sidetable(
                    self,
                    &mut builder,
                    ptr,
                    &model_name,
                )?;
            }

            builder.ins().return_(&[ptr]);
            builder.finalize(self.module.target_config());
        }

        self.record_ir(format_args!("model ctor '{model_name}'"), &ctx.func);

        self.module
            .define_function(func_id, &mut ctx)
            .map_err(|e| {
                CodegenError::new(format!("failed to define model ctor '{model_name}': {e}"))
            })?;
        Ok(())
    }

    fn compile_model_methods(&mut self, stmts: &[StmtId]) -> Result<(), CodegenError> {
        let model_defs: Vec<_> = stmts
            .iter()
            .filter_map(|&s| model_def_from_stmt(&self.arena, s))
            .collect();

        for md in &model_defs {
            let model_name = self.resolve_sym(md.name).to_string();
            let members = self.arena.model_members(md.members).to_vec();
            for member in members {
                if let ModelMember::Method(fn_def, decos) = member {
                    let method_name = self.resolve_sym(fn_def.name).to_string();
                    let mangled = format!("__nsl_model_{model_name}_{method_name}");
                    let (func_id, sig) = self
                        .registry
                        .functions
                        .get(&mangled)
                        .ok_or_else(|| {
                            CodegenError::new(format!("model method '{}' not registered", mangled))
                        })?
                        .clone();

                    let mut ctx = Context::for_function(Function::with_name_signature(
                        UserFuncName::user(0, self.next_func_index()),
                        sig.clone(),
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

                        // @fp8_compute on model method: use FP8 training matmul
                        if self.arena.decorators(decos).iter().any(|d| {
                            let syms = self.arena.symbols(d.name);
                            syms.len() == 1 && self.resolve_sym(syms[0]) == "fp8_compute"
                        }) || self.features.fp8_compute_fns.contains(&method_name)
                            || self.features.fp8_compute_fns.contains(&mangled)
                        {
                            state.flags.is_fp8_compute = true;
                        }

                        // First Cranelift param is self (pointer), declared
                        // or not: `fn forward(x)` may say `self.w` (spec §4).
                        // The checker declares `self` in every method, so the
                        // name is interned.
                        let self_val = builder.block_params(entry)[0];
                        if let Some(self_sym) = self.interner.get("self").map(nsl_ast::Symbol) {
                            let self_var = builder.declare_var(pointer_type());
                            builder.def_var(self_var, self_val);
                            state.variables.insert(self_sym, (self_var, pointer_type()));
                            state.param_symbols.insert(self_sym);
                        }

                        // Bind remaining params (skip "self" in AST)
                        let mut cl_param_idx = 1usize;
                        let fn_params = self.arena.params(fn_def.params).to_vec();
                        for param in &fn_params {
                            let pname = self.resolve_sym(param.name);
                            if pname == "self" {
                                continue;
                            }
                            let param_val = builder.block_params(entry)[cl_param_idx];
                            let cl_type = if cl_param_idx < sig.params.len() {
                                sig.params[cl_param_idx].value_type
                            } else {
                                cl_types::I64
                            };
                            let var = builder.declare_var(cl_type);
                            builder.def_var(var, param_val);
                            state.variables.insert(param.name, (var, cl_type));
                            state.param_symbols.insert(param.name);
                            cl_param_idx += 1;
                        }

                        #[cfg(feature = "experimental-wrga")]
                        let rewritten_stmts: Vec<StmtId> =
                            crate::wrga_adapter_rewrite::rewrite_stmts_for_model(
                                self,
                                &model_name,
                                &fn_def,
                                fn_def.body.stmts,
                            );
                        #[cfg(not(feature = "experimental-wrga"))]
                        let rewritten_stmts: Vec<StmtId> =
                            self.arena.stmts(fn_def.body.stmts).to_vec();

                        self.current_method_model_name = Some(model_name.clone());
                        let is_no_grad =
                            self.pause_if_no_grad(&mut builder, &mut state, &fn_def)?;
                        // Compile method body
                        let mut body_err: Option<CodegenError> = None;
                        state.tuples.returns_tuple =
                            crate::tuple_ownership::declares_tuple(&self.arena, fn_def.return_type);
                        state.returns_tensor =
                            self.declares_tensor(&self.arena, fn_def.return_type);
                        self.note_return_sources(
                            &mut builder,
                            &mut state,
                            &fn_params,
                            &rewritten_stmts,
                        );
                        self.open_owned_slots(&mut builder, &mut state, &rewritten_stmts);
                        state.number_names = self.number_names(&fn_params, &rewritten_stmts);
                        self.own_rebound_params(
                            &mut builder,
                            &mut state,
                            &fn_params,
                            &rewritten_stmts,
                        )?;
                        for stmt in rewritten_stmts {
                            if let Err(e) = self.compile_stmt(&mut builder, &mut state, stmt) {
                                body_err = Some(e);
                                break;
                            }
                        }
                        self.current_method_model_name = None;
                        if let Some(e) = body_err {
                            return Err(e);
                        }

                        // Add implicit return if body doesn't end with one
                        let current = state.current_block.unwrap_or(entry);
                        if !crate::types::is_block_filled(&builder, current) {
                            self.free_method_end(&mut builder, &mut state)?;
                            if is_no_grad {
                                self.compile_call_by_name(&mut builder, "nsl_tape_resume", &[])?;
                            }
                            if sig.returns.is_empty() {
                                builder.ins().return_(&[]);
                            } else {
                                let ret_type = sig.returns[0].value_type;
                                let zero = if ret_type == cl_types::F64 {
                                    builder.ins().f64const(0.0)
                                } else if ret_type == cl_types::F32 {
                                    builder.ins().f32const(0.0)
                                } else {
                                    builder.ins().iconst(ret_type, 0)
                                };
                                builder.ins().return_(&[zero]);
                            }
                        }

                        builder.finalize(self.module.target_config());
                    }

                    self.record_ir(format_args!("model method '{mangled}'"), &ctx.func);

                    self.module
                        .define_function(func_id, &mut ctx)
                        .map_err(|e| {
                            CodegenError::new(format!(
                                "failed to define model method '{mangled}': {e}"
                            ))
                        })?;
                }
            }
        }
        Ok(())
    }

    /// M62 Task 6: emit the Cranelift body for each `@export` model method's
    /// internal impl function (`__nsl_export_impl_<M>_<m>`), using
    /// `SelfResolution::WeightPtrsArray` so that `self.<field>` accesses are
    /// lowered to indexed loads from the caller-supplied weight-pointer array
    /// rather than struct-pointer offsets.
    ///
    /// Must be called *after* `compile_model_methods` (so normal method bodies
    /// are already defined) and *before* `finalize` (so the module has bodies
    /// for all declared FuncIds).
    pub fn compile_export_model_methods(&mut self, stmts: &[StmtId]) -> Result<(), CodegenError> {
        use crate::context::SelfResolution;

        let model_defs: Vec<_> = stmts
            .iter()
            .filter_map(|&s| {
                if let StmtKind::ModelDef(md) = self.arena.stmt_kind(s) {
                    Some(md.clone())
                } else {
                    None
                }
            })
            .collect();

        for md in &model_defs {
            let model_name = self.resolve_sym(md.name).to_string();
            let members = self.arena.model_members(md.members).to_vec();
            for member in members {
                if let ModelMember::Method(fn_def, decos) = member {
                    let is_export = self.arena.decorators(decos).iter().any(|d| {
                        let syms = self.arena.symbols(d.name);
                        syms.len() == 1 && self.resolve_sym(syms[0]) == "export"
                    });
                    if !is_export {
                        continue;
                    }

                    let method_name = self.resolve_sym(fn_def.name).to_string();
                    let key = (model_name.clone(), method_name.clone());
                    let (func_id, sig) = self
                        .models
                        .export_method_impls
                        .get(&key)
                        .ok_or_else(|| {
                            CodegenError::new(format!(
                                "@export impl '{}::{}' not registered in export_method_impls",
                                model_name, method_name
                            ))
                        })?
                        .clone();

                    let mut ctx = Context::for_function(Function::with_name_signature(
                        UserFuncName::user(0, self.next_func_index()),
                        sig.clone(),
                    ));
                    let mut fn_builder_ctx = FunctionBuilderContext::new();

                    {
                        let mut builder =
                            FunctionBuilder::new(&mut ctx.func, &mut fn_builder_ctx);
                        let mut state = FuncState::new();

                        let entry = builder.create_block();
                        builder.append_block_params_for_function_params(entry);
                        builder.switch_to_block(entry);
                        builder.seal_block(entry);
                        state.current_block = Some(entry);

                        // Leading Cranelift params: (weight_ptrs: i64, num_weights: i64)
                        let weight_ptrs_val = builder.block_params(entry)[0];
                        let _num_weights_val = builder.block_params(entry)[1];

                        let weight_ptrs_var = builder.declare_var(cl_types::I64);
                        builder.def_var(weight_ptrs_var, weight_ptrs_val);

                        state.self_resolution =
                            SelfResolution::WeightPtrsArray { weight_ptrs_var };

                        // Bind non-self method params starting at Cranelift param index 2.
                        let mut cl_param_idx = 2usize;
                        let fn_params = self.arena.params(fn_def.params).to_vec();
                        for param in &fn_params {
                            let pname = self.resolve_sym(param.name);
                            if pname == "self" {
                                continue;
                            }
                            let param_val = builder.block_params(entry)[cl_param_idx];
                            let cl_type = if cl_param_idx < sig.params.len() {
                                sig.params[cl_param_idx].value_type
                            } else {
                                cl_types::I64
                            };
                            let var = builder.declare_var(cl_type);
                            builder.def_var(var, param_val);
                            state.variables.insert(param.name, (var, cl_type));
                            state.param_symbols.insert(param.name);
                            cl_param_idx += 1;
                        }

                        // Set model context so compile_member_access can resolve
                        // synthesized adapter field accesses.
                        self.current_method_model_name = Some(model_name.clone());

                        let is_no_grad =
                            self.pause_if_no_grad(&mut builder, &mut state, &fn_def)?;

                        // Compile method body statements.
                        let mut body_err: Option<CodegenError> = None;
                        state.tuples.returns_tuple =
                            crate::tuple_ownership::declares_tuple(&self.arena, fn_def.return_type);
                        state.returns_tensor =
                            self.declares_tensor(&self.arena, fn_def.return_type);
                        let body_stmts = self.arena.stmts(fn_def.body.stmts).to_vec();
                        self.note_return_sources(&mut builder, &mut state, &fn_params, &body_stmts);
                        self.open_owned_slots(&mut builder, &mut state, &body_stmts);
                        state.number_names = self.number_names(&fn_params, &body_stmts);
                        self.own_rebound_params(&mut builder, &mut state, &fn_params, &body_stmts)?;
                        for stmt in body_stmts {
                            if let Err(e) = self.compile_stmt(&mut builder, &mut state, stmt) {
                                body_err = Some(e);
                                break;
                            }
                        }
                        self.current_method_model_name = None;
                        if let Some(e) = body_err {
                            return Err(e);
                        }

                        // Add implicit return if body doesn't end with one.
                        let current = state.current_block.unwrap_or(entry);
                        if !crate::types::is_block_filled(&builder, current) {
                            self.free_method_end(&mut builder, &mut state)?;
                            if is_no_grad {
                                self.compile_call_by_name(&mut builder, "nsl_tape_resume", &[])?;
                            }
                            if sig.returns.is_empty() {
                                builder.ins().return_(&[]);
                            } else {
                                let ret_type = sig.returns[0].value_type;
                                let zero = if ret_type == cl_types::F64 {
                                    builder.ins().f64const(0.0)
                                } else if ret_type == cl_types::F32 {
                                    builder.ins().f32const(0.0)
                                } else {
                                    builder.ins().iconst(ret_type, 0)
                                };
                                builder.ins().return_(&[zero]);
                            }
                        }

                        builder.finalize(self.module.target_config());
                    }

                    self.record_ir(
                        format_args!(
                            "@export impl '__nsl_export_impl_{model_name}_{method_name}'"
                        ),
                        &ctx.func,
                    );

                    self.module.define_function(func_id, &mut ctx).map_err(
                        |e| {
                            CodegenError::new(format!(
                                "failed to define @export impl '{}::{}': {:?}",
                                model_name, method_name, e
                            ))
                        },
                    )?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsl_errors::{FileId, Level};

    #[test]
    fn a_modules_facts_list_what_is_read_and_what_is_new() {
        let src = "model M:
    saved: Tensor = ones([4])
    fn doubled(self, x: Tensor) -> Tensor:
        return x * 2.0
    fn keeps(self, x: Tensor) -> Tensor:
        self.saved = x
        return x * 2.0
    fn pair(self, x: Tensor) -> (Tensor, Tensor):
        return (x * 1.0, x)
    @no_grad
    fn quiet(self, x: Tensor) -> Tensor:
        return x * 2.0

fn hands_back(x: Tensor) -> Tensor:
    return x

@no_grad
fn decorated(x: Tensor) -> Tensor:
    return x * 2.0
";
        let mut interner = nsl_lexer::Interner::new();
        let (tokens, _) = nsl_lexer::tokenize(src, FileId(0), &mut interner);
        let parsed = nsl_parser::parse(&tokens, &mut interner);
        let analysis = nsl_semantic::analyze(&parsed.module, &mut interner);
        let errors: Vec<_> = (parsed.diagnostics.iter().chain(&analysis.diagnostics))
            .filter(|d| matches!(d.level, Level::Error))
            .map(|d| &d.message)
            .collect();
        assert!(errors.is_empty(), "{errors:?}");
        let mut options = crate::CompileOptions::default();
        options.imported_model.facts_out = Some(Default::default());
        let mut compiler =
            Compiler::new(&parsed.module.arena, &interner, &analysis.type_map, &options).unwrap();
        let stmts = parsed.module.stmts();
        compiler.collect_structs(stmts).unwrap();
        compiler.collect_models(stmts).unwrap();
        compiler.declare_runtime_functions().unwrap();
        compiler.declare_user_functions(stmts).unwrap();
        compiler.build_escape_analysis(stmts);
        let facts = compiler.ownership_facts(stmts);
        let reads = |key: &str| facts.only_reads.get(key).map(|reads| reads[0]);
        assert_eq!(reads("M::doubled"), Some(true));
        assert_eq!(reads("M::keeps"), Some(false));
        assert_eq!(reads("hands_back"), Some(false));
        // Decorated: not listed.
        assert_eq!(reads("M::quiet"), None);
        assert_eq!(reads("decorated"), None);
        let mut new: Vec<&str> = facts.new_returns.iter().map(String::as_str).collect();
        new.sort_unstable();
        assert_eq!(new, ["M::doubled", "M::keeps", "M::pair#0"]);
        // One flag per call argument, without the receiver.
        let proven = |key: &str| facts.proven.get(key).cloned();
        assert_eq!(proven("M::doubled"), Some(vec![true]));
        assert_eq!(proven("M::keeps"), Some(vec![false]));
        assert_eq!(proven("M::pair"), Some(vec![false]));
        assert_eq!(proven("hands_back"), Some(vec![false]));
        assert_eq!(proven("M::quiet"), None);
        assert_eq!(proven("decorated"), None);
        // Nothing is proven where the facts of another module would not apply.
        let mut linear = options.clone();
        linear.linear_types_enabled = true;
        let mut compiler =
            Compiler::new(&parsed.module.arena, &interner, &analysis.type_map, &linear).unwrap();
        compiler.collect_structs(stmts).unwrap();
        compiler.collect_models(stmts).unwrap();
        compiler.declare_runtime_functions().unwrap();
        compiler.declare_user_functions(stmts).unwrap();
        compiler.build_escape_analysis(stmts);
        assert!(compiler.ownership_facts(stmts).proven.is_empty());
    }

    #[test]
    fn a_name_two_compiles_claim_loses_its_proof() {
        let facts = |reads: &[bool], new: &[&str]| crate::OwnershipFacts {
            only_reads: [("f".to_string(), reads.to_vec())].into_iter().collect(),
            new_returns: new.iter().map(|k| k.to_string()).collect(),
            proven: [("f".to_string(), reads.to_vec())].into_iter().collect(),
        };
        let mut merged = crate::OwnershipFacts::default();
        merged.merge(facts(&[true, true], &["f", "f#0"]));
        assert_eq!(merged.proven.len(), 1);
        merged.merge(facts(&[true, false], &["f#0"]));
        assert_eq!(merged.proven.len(), 0);
        assert_eq!(merged.only_reads["f"], [true, false]);
        let new: Vec<&str> = merged.new_returns.iter().map(String::as_str).collect();
        assert_eq!(new, ["f#0"]);
    }
}
