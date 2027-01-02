use std::collections::HashMap;

use cranelift_codegen::ir::{
    types as cl_types, AbiParam, Function, InstBuilder, MemFlagsData, Signature, UserFuncName,
};
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{Linkage, Module};

use nsl_ast::arena::AstArena;
use nsl_ast::block::DatatypeMethodKind;
use nsl_ast::decl::ModelMember;
use nsl_ast::stmt::StmtKind;
use nsl_ast::StmtId;
use nsl_ast::types::TypeExprKind;

use super::{mangle_name, Compiler};
use crate::error::CodegenError;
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

impl Compiler<'_> {
    // ── Pass 1: Declare functions ───────────────────────────────────

    pub fn declare_runtime_functions(&mut self) -> Result<(), CodegenError> {
        self.registry.runtime_fns =
            crate::builtins::declare_runtime_functions(&mut self.module, self.call_conv)?;
        Ok(())
    }

    pub fn declare_user_functions(&mut self, stmts: &[StmtId]) -> Result<(), CodegenError> {
        self.declare_user_functions_with_linkage(stmts, Linkage::Local)
    }

    pub fn declare_user_functions_with_linkage(
        &mut self,
        stmts: &[StmtId],
        linkage: Linkage,
    ) -> Result<(), CodegenError> {
        self.declare_user_functions_selective(stmts, linkage, None, None)
    }

    /// Declare user functions, structs, and models, allowing individual
    /// top-level non-`@export` functions to override their linkage:
    /// - functions in `export_only` get `Linkage::Export`
    /// - functions in `import_fns` get `Linkage::Import`
    /// - all other functions, structs, and models use `linkage`
    pub fn declare_user_functions_selective(
        &mut self,
        stmts: &[StmtId],
        linkage: Linkage,
        export_only: Option<&std::collections::HashSet<String>>,
        import_fns: Option<&std::collections::HashSet<String>>,
    ) -> Result<(), CodegenError> {
        for &stmt in stmts {
            let (fn_def, decorators) = match *self.arena.stmt_kind(stmt) {
                StmtKind::FnDef(ref fd) => (fd.clone(), None),
                StmtKind::Decorated { decorators, stmt } => {
                    if let StmtKind::FnDef(ref fd) = *self.arena.stmt_kind(stmt) {
                        (fd.clone(), Some(decorators))
                    } else {
                        continue;
                    }
                }
                _ => continue,
            };
            let raw_name = self.resolve_sym(fn_def.name).to_string();
            let cranelift_name = mangle_name(&self.module_prefix, &raw_name);
            let sig = self.build_fn_signature(&fn_def);

            // M62: @export override — if decorated, use Export linkage and an
            // unmangled (or user-named) symbol so C consumers see a clean ABI.
            let (is_export, override_name) = match decorators {
                Some(decos) => extract_export_decorator(&self.arena, decos, self.interner),
                None => (false, None),
            };
            if is_export {
                // 1. Internal implementation: mangled name + Linkage::Local + NSL-internal ABI.
                let impl_symbol = format!("__nsl_export_impl_{}", raw_name);
                let impl_func_id = self
                    .module
                    .declare_function(&impl_symbol, Linkage::Local, &sig)
                    .map_err(|e| {
                        CodegenError::new(format!("failed to declare impl fn '{raw_name}': {e}"))
                    })?;
                self.registry
                    .functions
                    .insert(raw_name.clone(), (impl_func_id, sig.clone()));

                // 2. C-ABI wrapper: exported name + Linkage::Export + C-ABI signature.
                let wrapper_symbol = override_name
                    .unwrap_or_else(|| raw_name.clone());
                let info = crate::c_header::ExportInfo::from_fn_def(
                    &self.arena,
                    &fn_def,
                    &raw_name,
                    &wrapper_symbol,
                    self.interner,
                );
                let call_conv = self.module.target_config().default_call_conv;
                let wrapper_sig =
                    crate::c_wrapper::build_c_abi_wrapper_signature(&info, call_conv);
                let wrapper_func_id = self
                    .module
                    .declare_function(&wrapper_symbol, Linkage::Export, &wrapper_sig)
                    .map_err(|e| {
                        CodegenError::new(format!(
                            "failed to declare wrapper fn '{wrapper_symbol}': {e}"
                        ))
                    })?;
                // Non-preemptible sibling for INTERNAL callers (the dispatch
                // wrapper) — see `ExportWrapper::local_func_id` for why a
                // call through the exported name is a symbol-interposition
                // hazard in both directions.
                let local_symbol = format!("__nsl_typed_local_{}", wrapper_symbol);
                let local_func_id = self
                    .module
                    .declare_function(&local_symbol, Linkage::Local, &wrapper_sig)
                    .map_err(|e| {
                        CodegenError::new(format!(
                            "failed to declare local wrapper fn '{local_symbol}': {e}"
                        ))
                    })?;

                // 3. Track for wrapper-body emission + header emission.
                self.features
                    .export_wrappers
                    .push(crate::c_wrapper::ExportWrapper {
                        impl_func_id,
                        impl_sig: sig,
                        wrapper_func_id,
                        local_func_id,
                        raw_name: raw_name.clone(),
                        export_info: info.clone(),
                        is_model_method: false,
                    });
                self.features.export_functions.push(info);
            } else {
                let fn_linkage = if import_fns.is_some_and(|s| s.contains(&raw_name)) {
                    Linkage::Import
                } else if export_only.is_some_and(|s| s.contains(&raw_name)) {
                    Linkage::Export
                } else {
                    linkage
                };
                let func_id = self
                    .module
                    .declare_function(&cranelift_name, fn_linkage, &sig)
                    .map_err(|e| {
                        CodegenError::new(format!("failed to declare fn '{raw_name}': {e}"))
                    })?;
                self.registry
                    .functions
                    .insert(raw_name.clone(), (func_id, sig));
            }

            // Track decorated functions
            if let Some(decos) = decorators {
                for d in self.arena.decorators(decos) {
                    let syms = self.arena.symbols(d.name);
                    if syms.len() == 1 {
                        let dname = self.resolve_sym(syms[0]);
                        if dname == "no_grad" {
                            self.registry.no_grad_defs.insert(fn_def.span);
                        } else if dname == "test" {
                            self.registry.test_fns.push(raw_name.clone());
                        } else if dname == "fp8_compute" {
                            self.features.fp8_compute_fns.insert(raw_name.clone());
                        }
                    }
                }
                // M39: Extract @vmap from function decorators
                if let Some(vmap_config) = crate::vmap::extract_vmap_decorator(
                    &self.arena,
                    self.arena.decorators(decos),
                    &|sym| self.resolve_sym(sym),
                ) {
                    self.features
                        .vmap_configs
                        .insert(raw_name.clone(), vmap_config);
                }
            }
        }

        // Collect model names so we skip them in the struct constructor loop
        let model_name_set: std::collections::HashSet<String> = stmts
            .iter()
            .filter_map(|&s| model_def_from_stmt(&self.arena, s))
            .map(|md| self.resolve_sym(md.name).to_string())
            .collect();

        // A constructor of an imported struct is this object's own copy; only
        // the module declaring the struct exports one.
        let own_structs: std::collections::HashSet<String> = stmts
            .iter()
            .filter_map(|&s| match *self.arena.stmt_kind(s) {
                StmtKind::StructDef(ref sd) => Some(sd.name),
                StmtKind::Decorated { stmt, .. } => match *self.arena.stmt_kind(stmt) {
                    StmtKind::StructDef(ref sd) => Some(sd.name),
                    _ => None,
                },
                _ => None,
            })
            .map(|name| self.resolve_sym(name).to_string())
            .collect();
        let model_linkage = if self.compile_options.export.model_symbols { Linkage::Export } else { linkage };

        let struct_names: Vec<String> = self
            .types
            .struct_layouts
            .keys()
            .filter(|k| {
                !model_name_set.contains(*k) && !self.models.imported_model_names.contains(*k)
            })
            .cloned()
            .collect();
        for sname in struct_names {
            let layout = &self.types.struct_layouts[&sname];
            let mut sig = self.module.make_signature();
            sig.call_conv = self.call_conv;
            for field in &layout.fields {
                sig.params.push(AbiParam::new(field.cl_type));
            }
            sig.returns.push(AbiParam::new(pointer_type()));
            let struct_linkage = if own_structs.contains(&sname) { linkage } else { Linkage::Local };
            let func_id = self
                .module
                .declare_function(&format!("__nsl_struct_{sname}"), struct_linkage, &sig)
                .map_err(|e| {
                    CodegenError::new(format!("failed to declare struct ctor '{sname}': {e}"))
                })?;
            self.registry.functions.insert(sname, (func_id, sig));
        }

        // Declare model constructors and methods
        let model_defs: Vec<_> = stmts
            .iter()
            .filter_map(|&s| model_def_from_stmt(&self.arena, s))
            .collect();

        for md in &model_defs {
            let model_name = self.resolve_sym(md.name).to_string();

            // Constructor: takes constructor params, returns pointer
            let mut ctor_sig = self.module.make_signature();
            ctor_sig.call_conv = self.call_conv;
            for param in self.arena.params(md.params) {
                let cl_type = if let Some(type_ann) = param.type_ann {
                    match *self.arena.type_kind(type_ann) {
                        TypeExprKind::Named(sym) => self.resolve_type_name_to_cl(sym),
                        _ => cl_types::I64,
                    }
                } else {
                    cl_types::I64
                };
                ctor_sig.params.push(AbiParam::new(cl_type));
            }
            ctor_sig.returns.push(AbiParam::new(pointer_type()));
            let ctor_name = format!("__nsl_model_{model_name}");
            let ctor_id = self
                .module
                .declare_function(&ctor_name, model_linkage, &ctor_sig)
                .map_err(|e| {
                    CodegenError::new(format!("failed to declare model ctor '{model_name}': {e}"))
                })?;
            self.registry
                .functions
                .insert(model_name.clone(), (ctor_id, ctor_sig));

            // Methods
            let mut method_map = HashMap::new();
            let members = self.arena.model_members(md.members).to_vec();
            for member in members {
                if let ModelMember::Method(fn_def, decos) = member {
                    let method_name = self.resolve_sym(fn_def.name).to_string();
                    let mangled = format!("__nsl_model_{model_name}_{method_name}");

                    let mut method_sig = self.module.make_signature();
                    method_sig.call_conv = self.call_conv;
                    // First param: self pointer
                    method_sig.params.push(AbiParam::new(pointer_type()));
                    // Remaining params (skip "self" in AST)
                    for param in self.arena.params(fn_def.params) {
                        let pname = self.resolve_sym(param.name);
                        if pname == "self" {
                            continue;
                        }
                        let cl_type = if let Some(type_ann) = param.type_ann {
                            match *self.arena.type_kind(type_ann) {
                                TypeExprKind::Named(sym) => self.resolve_type_name_to_cl(sym),
                                _ => cl_types::I64,
                            }
                        } else {
                            cl_types::I64
                        };
                        method_sig.params.push(AbiParam::new(cl_type));
                    }
                    // Return type
                    if let Some(ret_type) = fn_def.return_type {
                        match *self.arena.type_kind(ret_type) {
                            TypeExprKind::Named(sym) => {
                                let name = self.resolve_sym(sym);
                                if name != "void" {
                                    method_sig
                                        .returns
                                        .push(AbiParam::new(self.resolve_type_name_to_cl(sym)));
                                }
                            }
                            _ => {
                                method_sig.returns.push(AbiParam::new(cl_types::I64));
                            }
                        }
                    } else {
                        method_sig.returns.push(AbiParam::new(cl_types::I64));
                    }

                    let method_id = self
                        .module
                        .declare_function(&mangled, model_linkage, &method_sig)
                        .map_err(|e| {
                            CodegenError::new(format!(
                                "failed to declare model method '{mangled}': {e}"
                            ))
                        })?;
                    self.registry
                        .functions
                        .insert(mangled.clone(), (method_id, method_sig));

                    if !decos.is_empty() {
                        // M62 Task 5: If the method is decorated with @export, declare:
                        //   1. An internal impl `__nsl_export_impl_<Model>_<method>` with
                        //      `(weight_ptrs: i64, num_weights: i64, ...tensor_inputs) -> i64`
                        //   2. A C-ABI wrapper under the exported symbol name.
                        let (is_export, override_name) =
                            extract_export_decorator(&self.arena, decos, self.interner);
                        if is_export {
                            // Build impl signature: leading weight_ptrs + num_weights,
                            // then tensor/scalar inputs (skip "self"), same return as method.
                            let mut impl_sig = self.module.make_signature();
                            impl_sig.call_conv = self.call_conv;
                            // weight_ptrs: i64 (pointer-to-pointer array)
                            impl_sig
                                .params
                                .push(AbiParam::new(cl_types::I64));
                            // num_weights: i64
                            impl_sig
                                .params
                                .push(AbiParam::new(cl_types::I64));
                            // Remaining non-self params
                            for param in self.arena.params(fn_def.params) {
                                let pname = self.resolve_sym(param.name);
                                if pname == "self" {
                                    continue;
                                }
                                let cl_type = if let Some(type_ann) = param.type_ann {
                                    match *self.arena.type_kind(type_ann) {
                                        TypeExprKind::Named(sym) => {
                                            self.resolve_type_name_to_cl(sym)
                                        }
                                        _ => cl_types::I64,
                                    }
                                } else {
                                    cl_types::I64
                                };
                                impl_sig.params.push(AbiParam::new(cl_type));
                            }
                            // Return type mirrors the normal method return
                            if let Some(ret_type) = fn_def.return_type {
                                match *self.arena.type_kind(ret_type) {
                                    TypeExprKind::Named(sym) => {
                                        let rname = self.resolve_sym(sym);
                                        if rname != "void" {
                                            impl_sig.returns.push(AbiParam::new(
                                                self.resolve_type_name_to_cl(sym),
                                            ));
                                        }
                                    }
                                    _ => {
                                        impl_sig.returns.push(AbiParam::new(cl_types::I64));
                                    }
                                }
                            } else {
                                impl_sig.returns.push(AbiParam::new(cl_types::I64));
                            }

                            let impl_name =
                                format!("__nsl_export_impl_{model_name}_{method_name}");
                            let impl_func_id = self
                                .module
                                .declare_function(&impl_name, Linkage::Local, &impl_sig)
                                .map_err(|e| {
                                    CodegenError::new(format!(
                                        "failed to declare @export impl '{impl_name}': {e}"
                                    ))
                                })?;

                            self.models.export_method_impls.insert(
                                (model_name.clone(), method_name.clone()),
                                (impl_func_id, impl_sig.clone()),
                            );

                            // Build ExportInfo from the fn_def (skips "self"; that param will
                            // not appear in the C header — the model pointer is implicit).
                            let wrapper_symbol = override_name
                                .clone()
                                .unwrap_or_else(|| method_name.clone());
                            let info = crate::c_header::ExportInfo::from_fn_def(
                                &self.arena,
                                &fn_def,
                                &method_name,
                                &wrapper_symbol,
                                self.interner,
                            );
                            let call_conv = self.module.target_config().default_call_conv;
                            let wrapper_sig =
                                crate::c_wrapper::build_c_abi_wrapper_signature(&info, call_conv);
                            let wrapper_func_id = self
                                .module
                                .declare_function(
                                    &wrapper_symbol,
                                    Linkage::Export,
                                    &wrapper_sig,
                                )
                                .map_err(|e| {
                                    CodegenError::new(format!(
                                        "failed to declare @export wrapper '{wrapper_symbol}': {e}"
                                    ))
                                })?;
                            // Non-preemptible sibling for internal callers —
                            // see `ExportWrapper::local_func_id`.
                            let local_symbol =
                                format!("__nsl_typed_local_{}", wrapper_symbol);
                            let local_func_id = self
                                .module
                                .declare_function(
                                    &local_symbol,
                                    Linkage::Local,
                                    &wrapper_sig,
                                )
                                .map_err(|e| {
                                    CodegenError::new(format!(
                                        "failed to declare local wrapper \
                                         '{local_symbol}': {e}"
                                    ))
                                })?;

                            self.features
                                .export_wrappers
                                .push(crate::c_wrapper::ExportWrapper {
                                    impl_func_id,
                                    impl_sig: impl_sig.clone(),
                                    wrapper_func_id,
                                    local_func_id,
                                    raw_name: method_name.clone(),
                                    export_info: info.clone(),
                                    is_model_method: true,
                                });
                            self.features.export_functions.push(info);
                        }
                    }

                    method_map.insert(method_name, mangled);
                }
            }
            self.models.model_methods.insert(model_name, method_map);
        }

        // Source AD inlines model methods, the imported ones included, and
        // must know which of them are `@no_grad`.
        self.registry.no_grad_defs.extend(
            self.compile_options.imported_model.functions.no_grad_methods.iter().copied(),
        );

        for (model, fields) in &self.compile_options.imported_model.functions.container_fields {
            self.models.model_container_fields.entry(model.clone()).or_insert(fields.clone());
        }

        // Store model method FnDef bodies for source AD inlining
        for md in &model_defs {
            let model_name = self.resolve_sym(md.name).to_string();
            let mut body_map = HashMap::new();
            let members = self.arena.model_members(md.members).to_vec();
            for member in members {
                if let ModelMember::Method(fn_def, decos) = member {
                    let method_name = self.resolve_sym(fn_def.name).to_string();
                    for d in self.arena.decorators(decos) {
                        let syms = self.arena.symbols(d.name);
                        if syms.len() == 1 && self.resolve_sym(syms[0]) == "fp8_compute" {
                            self.features
                                .fp8_compute_methods
                                .insert(format!("{model_name}::{method_name}"));
                        }
                        if syms.len() == 1 && self.resolve_sym(syms[0]) == "no_grad" {
                            self.registry.no_grad_defs.insert(fn_def.span);
                        }
                    }
                    body_map.insert(method_name, fn_def);
                }
            }
            if !body_map.is_empty() {
                self.models.model_arenas.remove(&model_name);
                self.models.model_method_bodies.insert(model_name, body_map);
            }
        }

        Ok(())
    }

    /// Declare functions imported from other modules (Linkage::Import).
    /// Declare imported functions from other modules.
    /// Each entry is (raw_name, mangled_name, signature).
    /// The mangled name is used for the Cranelift symbol (must match the export),
    /// while the raw name is used as the lookup key in self.registry.functions.
    pub fn declare_imported_functions(
        &mut self,
        imports: &[(String, String, Signature)],
    ) -> Result<(), CodegenError> {
        for (raw_name, mangled_name, sig) in imports {
            let func_id = self
                .module
                .declare_function(mangled_name, Linkage::Import, sig)
                .map_err(|e| {
                    CodegenError::new(format!("failed to declare imported fn '{raw_name}': {e}"))
                })?;
            self.registry
                .functions
                .insert(raw_name.clone(), (func_id, sig.clone()));
        }
        Ok(())
    }

    pub fn build_fn_signature(&self, fn_def: &nsl_ast::decl::FnDef) -> Signature {
        let mut sig = self.module.make_signature();
        sig.call_conv = self.call_conv;

        for param in self.arena.params(fn_def.params) {
            let cl_type = if let Some(type_ann) = param.type_ann {
                match *self.arena.type_kind(type_ann) {
                    TypeExprKind::Named(sym) => self.resolve_type_name_to_cl(sym),
                    _ => cl_types::I64,
                }
            } else {
                cl_types::I64
            };
            sig.params.push(AbiParam::new(cl_type));
        }

        if let Some(ret_type) = fn_def.return_type {
            match *self.arena.type_kind(ret_type) {
                TypeExprKind::Named(sym) => {
                    let name = self.resolve_sym(sym);
                    if name != "void" {
                        sig.returns
                            .push(AbiParam::new(self.resolve_type_name_to_cl(sym)));
                    }
                }
                _ => {
                    sig.returns.push(AbiParam::new(cl_types::I64));
                }
            }
        }
        sig
    }

    /// Build signatures for all model ctors and methods in a module's AST.
    /// Returns (raw_name, mangled_name, signature) tuples for use as imported_fns.
    pub fn build_model_signatures(&mut self, stmts: &[StmtId]) -> Vec<(String, String, Signature)> {
        let mut result = Vec::new();

        for &stmt in stmts {
            if let Some(md) = model_def_from_stmt(&self.arena, stmt) {
                let model_name = self.resolve_sym(md.name).to_string();

                // Constructor signature: (params...) -> ptr
                let mut ctor_sig = self.module.make_signature();
                ctor_sig.call_conv = self.call_conv;
                for param in self.arena.params(md.params) {
                    let cl_type = if let Some(type_ann) = param.type_ann {
                        match *self.arena.type_kind(type_ann) {
                            TypeExprKind::Named(sym) => self.resolve_type_name_to_cl(sym),
                            _ => cl_types::I64,
                        }
                    } else {
                        cl_types::I64
                    };
                    ctor_sig.params.push(AbiParam::new(cl_type));
                }
                ctor_sig.returns.push(AbiParam::new(pointer_type()));
                let ctor_mangled = format!("__nsl_model_{model_name}");
                result.push((model_name.clone(), ctor_mangled, ctor_sig));

                // Method signatures
                for member in self.arena.model_members(md.members) {
                    if let nsl_ast::decl::ModelMember::Method(fn_def, _decos) = member {
                        let method_name = self.resolve_sym(fn_def.name).to_string();
                        let mangled = format!("__nsl_model_{model_name}_{method_name}");

                        let mut method_sig = self.module.make_signature();
                        method_sig.call_conv = self.call_conv;
                        // First param: self pointer
                        method_sig.params.push(AbiParam::new(pointer_type()));
                        // Remaining params (skip "self")
                        for param in self.arena.params(fn_def.params) {
                            let pname = self.resolve_sym(param.name);
                            if pname == "self" {
                                continue;
                            }
                            let cl_type = if let Some(type_ann) = param.type_ann {
                                match *self.arena.type_kind(type_ann) {
                                    TypeExprKind::Named(sym) => self.resolve_type_name_to_cl(sym),
                                    _ => cl_types::I64,
                                }
                            } else {
                                cl_types::I64
                            };
                            method_sig.params.push(AbiParam::new(cl_type));
                        }
                        // Return type
                        if let Some(ret_type) = fn_def.return_type {
                            match *self.arena.type_kind(ret_type) {
                                TypeExprKind::Named(sym) => {
                                    let name = self.resolve_sym(sym);
                                    if name != "void" {
                                        method_sig.returns.push(AbiParam::new(
                                            self.resolve_type_name_to_cl(sym),
                                        ));
                                    }
                                }
                                _ => {
                                    method_sig.returns.push(AbiParam::new(cl_types::I64));
                                }
                            }
                        } else {
                            method_sig.returns.push(AbiParam::new(cl_types::I64));
                        }

                        result.push((mangled.clone(), mangled, method_sig));
                    }
                }
            }
        }

        result
    }

    // ── Compile custom datatype definitions (before kernels) ──

    pub fn compile_datatype_defs(&mut self, stmts: &[StmtId]) -> Result<(), CodegenError> {
        for &stmt in stmts {
            let def = match *self.arena.stmt_kind(stmt) {
                StmtKind::DatatypeDef(ref d) => d.clone(),
                _ => continue,
            };
            {
                let dtype_name = self.resolve_sym(def.name).to_string();
                let id = 256u16 + self.types.custom_dtype_ids.len() as u16;
                self.types.custom_dtype_ids.insert(dtype_name.clone(), id);

                // Compile each method as a standalone Cranelift function
                let methods = self.arena.datatype_methods(def.methods).to_vec();
                for method in methods {
                    let fn_suffix = match method.kind {
                        DatatypeMethodKind::Pack => "pack",
                        DatatypeMethodKind::Unpack => "unpack",
                    };

                    let fn_name = format!("__nsl_dtype_{}_{}", dtype_name, fn_suffix);
                    let is_block_mode = def.block_size.unwrap_or(0) > 0;

                    // Build signature using the runtime's calling convention, NOT the
                    // NSL-level type annotations.  The runtime transmutes function
                    // pointers to a fixed ABI:
                    //   element-wise  pack:   extern "C" fn(f64) -> i64
                    //   element-wise  unpack: extern "C" fn(i64) -> f64
                    //   block-wise    pack:   extern "C" fn(*const f64, i64, *mut u8)
                    //   block-wise    unpack: extern "C" fn(*const u8, i64, *mut f64)
                    let mut sig = self.module.make_signature();
                    sig.call_conv = self.call_conv;

                    match (method.kind, is_block_mode) {
                        (DatatypeMethodKind::Pack, false) => {
                            // element-wise pack: fn(i64) -> i64
                            // Runtime passes f64 bits as i64 and expects packed i64 back.
                            // The body bitcasts i64→f64 so the user-visible param is float.
                            sig.params.push(AbiParam::new(cl_types::I64));
                            sig.returns.push(AbiParam::new(cl_types::I64));
                        }
                        (DatatypeMethodKind::Unpack, false) => {
                            // element-wise unpack: fn(i64) -> i64
                            // Runtime passes packed i64, expects f64 bits as i64 back.
                            sig.params.push(AbiParam::new(cl_types::I64));
                            sig.returns.push(AbiParam::new(cl_types::I64));
                        }
                        (DatatypeMethodKind::Pack, true) => {
                            // block-wise pack: fn(*const f64, i64, *mut u8) -> void
                            sig.params.push(AbiParam::new(cl_types::I64)); // ptr to f64 block
                            sig.params.push(AbiParam::new(cl_types::I64)); // block size
                            sig.params.push(AbiParam::new(cl_types::I64)); // ptr to output
                        }
                        (DatatypeMethodKind::Unpack, true) => {
                            // block-wise unpack: fn(*const u8, i64, *mut f64) -> void
                            sig.params.push(AbiParam::new(cl_types::I64)); // ptr to packed
                            sig.params.push(AbiParam::new(cl_types::I64)); // block size
                            sig.params.push(AbiParam::new(cl_types::I64)); // ptr to output
                        }
                    }

                    let func_id = self
                        .module
                        .declare_function(&fn_name, Linkage::Export, &sig)
                        .map_err(|e| {
                            CodegenError::new(format!(
                                "failed to declare dtype method '{fn_name}': {e}"
                            ))
                        })?;
                    self.registry
                        .functions
                        .insert(fn_name.clone(), (func_id, sig.clone()));

                    // Compile the method body
                    let mut ctx = Context::for_function(Function::with_name_signature(
                        UserFuncName::user(0, self.next_func_index()),
                        sig.clone(),
                    ));
                    let mut fn_builder_ctx = FunctionBuilderContext::new();

                    {
                        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fn_builder_ctx);
                        let mut state = crate::context::FuncState::new();
                        state.flags.in_dtype_method = true;

                        let entry = builder.create_block();
                        builder.append_block_params_for_function_params(entry);
                        builder.switch_to_block(entry);
                        builder.seal_block(entry);
                        state.current_block = Some(entry);

                        // Bind parameters.
                        // For element-wise pack: CL param is i64 (f64 bits), user expects f64.
                        //   Bitcast i64→f64 and declare the variable as F64.
                        // For element-wise unpack: CL param is i64, user expects i64. Direct bind.
                        // For block-wise: all params are i64 pointers/sizes. Direct bind.
                        let is_elem_pack =
                            !is_block_mode && method.kind == DatatypeMethodKind::Pack;
                        let method_params = self.arena.params(method.params).to_vec();
                        for (i, param) in method_params.iter().enumerate() {
                            if i >= sig.params.len() {
                                break;
                            }
                            let param_val = builder.block_params(entry)[i];
                            if is_elem_pack && i == 0 {
                                // Bitcast i64 → f64 for the value parameter
                                let f64_val = builder.ins().bitcast(
                                    cl_types::F64,
                                    MemFlagsData::new(),
                                    param_val,
                                );
                                let var = builder.declare_var(cl_types::F64);
                                builder.def_var(var, f64_val);
                                state.variables.insert(param.name, (var, cl_types::F64));
                                state.param_symbols.insert(param.name);
                            } else {
                                let cl_type = sig.params[i].value_type;
                                let var = builder.declare_var(cl_type);
                                builder.def_var(var, param_val);
                                state.variables.insert(param.name, (var, cl_type));
                                state.param_symbols.insert(param.name);
                            }
                        }

                        // Mark unpack methods so return statements bitcast f64→i64
                        let is_elem_unpack =
                            !is_block_mode && method.kind == DatatypeMethodKind::Unpack;
                        state.flags.dtype_unpack_ret_bitcast = is_elem_unpack;

                        // Compile body statements
                        let body_stmts = self.arena.stmts(method.body).to_vec();
                        for body_stmt in body_stmts {
                            self.compile_stmt(&mut builder, &mut state, body_stmt)?;
                        }

                        // Implicit return if not already terminated
                        let current = state.current_block.unwrap_or(entry);
                        if !crate::types::is_block_filled(&builder, current) {
                            if sig.returns.is_empty() {
                                builder.ins().return_(&[]);
                            } else {
                                let ret_type = sig.returns[0].value_type;
                                if ret_type == cl_types::F64 {
                                    let zero = builder.ins().f64const(0.0);
                                    builder.ins().return_(&[zero]);
                                } else if ret_type == cl_types::F32 {
                                    let zero = builder.ins().f32const(0.0);
                                    builder.ins().return_(&[zero]);
                                } else {
                                    let zero = builder.ins().iconst(ret_type, 0);
                                    builder.ins().return_(&[zero]);
                                }
                            }
                        }

                        builder.finalize(self.module.target_config());
                    }

                    self.record_ir(format_args!("dtype method '{fn_name}'"), &ctx.func);

                    self.module
                        .define_function(func_id, &mut ctx)
                        .map_err(|e| {
                            CodegenError::new(format!(
                                "failed to define dtype method '{fn_name}': {e}"
                            ))
                        })?;
                }

                // Intern the dtype name string for registration calls
                self.intern_string(&dtype_name)?;
            }
        }
        Ok(())
    }

    /// Emit registration calls for all custom dtypes into a function being built.
    /// Must be called inside a builder context (e.g., in compile_main).
    pub fn emit_dtype_registration(
        &mut self,
        builder: &mut FunctionBuilder,
        stmts: &[StmtId],
    ) -> Result<(), CodegenError> {
        for &stmt in stmts {
            if let StmtKind::DatatypeDef(ref def) = *self.arena.stmt_kind(stmt) {
                let dtype_name = self.resolve_sym(def.name).to_string();
                let id = match self.types.custom_dtype_ids.get(&dtype_name) {
                    Some(&id) => id,
                    None => continue,
                };
                let bit_width = def.bits.unwrap_or(0) as i64;
                let block_size = def.block_size.unwrap_or(0) as i64;

                // Compute packed_block_size from block_size and bit_width
                let packed_block_size = if block_size > 0 {
                    (block_size * bit_width + 7) / 8
                } else {
                    0i64
                };

                // Get function pointers for pack/unpack
                let pack_fn_name = format!("__nsl_dtype_{}_pack", dtype_name);
                let unpack_fn_name = format!("__nsl_dtype_{}_unpack", dtype_name);

                let pack_addr = if let Some((fid, _)) = self.registry.functions.get(&pack_fn_name) {
                    let fref = self.module.declare_func_in_func(*fid, builder.func);
                    builder.ins().func_addr(cl_types::I64, fref)
                } else {
                    builder.ins().iconst(cl_types::I64, 0)
                };
                let unpack_addr =
                    if let Some((fid, _)) = self.registry.functions.get(&unpack_fn_name) {
                        let fref = self.module.declare_func_in_func(*fid, builder.func);
                        builder.ins().func_addr(cl_types::I64, fref)
                    } else {
                        builder.ins().iconst(cl_types::I64, 0)
                    };

                // Get name data pointer and length
                let name_data_id = self.string_pool[&dtype_name];
                let name_gv = self.module.declare_data_in_func(name_data_id, builder.func);
                let name_ptr = builder.ins().symbol_value(cl_types::I64, name_gv);
                let name_len = builder.ins().iconst(cl_types::I64, dtype_name.len() as i64);

                let id_val = builder.ins().iconst(cl_types::I64, id as i64);
                let bw_val = builder.ins().iconst(cl_types::I64, bit_width);
                let bs_val = builder.ins().iconst(cl_types::I64, block_size);
                let pbs_val = builder.ins().iconst(cl_types::I64, packed_block_size);

                // Call nsl_register_custom_dtype(id, name_ptr, name_len, bit_width, block_size, packed_block_size, pack_fn, unpack_fn)
                let reg_id = self.registry.runtime_fns["nsl_register_custom_dtype"].0;
                let reg_ref = self.module.declare_func_in_func(reg_id, builder.func);
                builder.ins().call(
                    reg_ref,
                    &[
                        id_val,
                        name_ptr,
                        name_len,
                        bw_val,
                        bs_val,
                        pbs_val,
                        pack_addr,
                        unpack_addr,
                    ],
                );
            }
        }

        // Call nsl_finalize_dtype_registry() after all registrations
        if self.types.custom_dtype_ids.is_empty() {
            return Ok(());
        }
        let fin_id = self.registry.runtime_fns["nsl_finalize_dtype_registry"].0;
        let fin_ref = self.module.declare_func_in_func(fin_id, builder.func);
        builder.ins().call(fin_ref, &[]);

        Ok(())
    }
}

/// Extract `@export` info from a list of decorators. Returns
/// `(is_export, Option<override_name>)`. `Interner` is passed by
/// reference so this can be unit-tested without a full `Compiler`.
fn extract_export_decorator(
    arena: &AstArena,
    decorators: nsl_ast::DecoratorSlice,
    interner: &nsl_lexer::Interner,
) -> (bool, Option<String>) {
    let mut is_export = false;
    let mut override_name: Option<String> = None;

    for d in arena.decorators(decorators) {
        let syms = arena.symbols(d.name);
        if syms.len() != 1 {
            continue;
        }
        let dname = interner.resolve(syms[0].0).unwrap_or("");
        if dname != "export" {
            continue;
        }
        is_export = true;
        if let Some(args) = d.args {
            for arg in arena.args(args) {
                if let Some(name_sym) = arg.name {
                    let arg_name = interner.resolve(name_sym.0).unwrap_or("");
                    if arg_name == "name"
                        && let nsl_ast::expr::ExprKind::StringLiteral(s) =
                            *arena.expr_kind(arg.value)
                    {
                        override_name = Some(arena.str(s).to_string());
                    }
                }
            }
        }
    }

    (is_export, override_name)
}

#[cfg(test)]
mod export_tests {
    use super::*;
    use nsl_ast::decl::Decorator;
use nsl_ast::DecoratorSlice;
    use string_interner::StringInterner;

    fn decorator_no_args(
        arena: &mut AstArena,
        name: &str,
        interner: &mut nsl_lexer::Interner,
    ) -> Decorator {
        let sym = nsl_ast::Symbol(interner.get_or_intern(name));
        let syms = arena.alloc_symbols([sym]);
        Decorator {
            name: syms,
            args: None,
            span: nsl_ast::Span::dummy(),
        }
    }

    fn decorator_with_name_arg(
        arena: &mut AstArena,
        decorator_name: &str,
        kwarg_name: &str,
        kwarg_val: &str,
        interner: &mut nsl_lexer::Interner,
    ) -> Decorator {
        let dname_sym = nsl_ast::Symbol(interner.get_or_intern(decorator_name));
        let kname_sym = nsl_ast::Symbol(interner.get_or_intern(kwarg_name));
        let dsyms = arena.alloc_symbols([dname_sym]);
        let str_id = arena.intern_str(kwarg_val);
        let val_expr = arena.alloc_expr(
            nsl_ast::expr::ExprKind::StringLiteral(str_id),
            nsl_ast::Span::dummy(),
        );
        let args = arena.alloc_args([nsl_ast::expr::Arg {
            name: Some(kname_sym),
            value: val_expr,
            span: nsl_ast::Span::dummy(),
        }]);
        Decorator {
            name: dsyms,
            args: Some(args),
            span: nsl_ast::Span::dummy(),
        }
    }

    #[test]
    fn extract_export_from_decorators_no_decorator() {
        let arena = AstArena::new();
        let interner: nsl_lexer::Interner = StringInterner::new();
        let (is_export, override_name) =
            extract_export_decorator(&arena, DecoratorSlice::EMPTY, &interner);
        assert!(!is_export);
        assert_eq!(override_name, None);
    }

    #[test]
    fn extract_export_from_decorators_bare_export() {
        let mut arena = AstArena::new();
        let mut interner: nsl_lexer::Interner = StringInterner::new();
        let d = decorator_no_args(&mut arena, "export", &mut interner);
        let decos = arena.alloc_decorators([d]);
        let (is_export, override_name) = extract_export_decorator(&arena, decos, &interner);
        assert!(is_export);
        assert_eq!(override_name, None);
    }

    #[test]
    fn extract_export_from_decorators_with_name() {
        let mut arena = AstArena::new();
        let mut interner: nsl_lexer::Interner = StringInterner::new();
        let d = decorator_with_name_arg(&mut arena, "export", "name", "predict", &mut interner);
        let decos = arena.alloc_decorators([d]);
        let (is_export, override_name) = extract_export_decorator(&arena, decos, &interner);
        assert!(is_export);
        assert_eq!(override_name, Some("predict".to_string()));
    }

    #[test]
    fn extract_export_from_decorators_ignores_non_export() {
        let mut arena = AstArena::new();
        let mut interner: nsl_lexer::Interner = StringInterner::new();
        let d = decorator_no_args(&mut arena, "no_grad", &mut interner);
        let decos = arena.alloc_decorators([d]);
        let (is_export, override_name) = extract_export_decorator(&arena, decos, &interner);
        assert!(!is_export);
        assert_eq!(override_name, None);
    }
}
