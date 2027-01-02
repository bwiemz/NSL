//! Content-hashed per-definition dependency graph and two-level SHA-256
//! invalidation for incremental `nsl check`, `nsl build`, and `nsl test`.
//!
//! Every top-level statement in a [`Module`] receives a deterministic [`DefId`]
//! and [`DefKey`], a span-normalized [`DefNode::sig_hash`] (signature + transitive
//! signature references), and a span-normalized [`DefNode::body_hash`] (body +
//! self `sig_hash` + direct dependencies' `sig_hash`).
//!
//! Whitespace, comments, and line-number shifts leave both hashes identical.
//! Editing a function body without changing its signature changes only that
//! function's `body_hash`; callers' `body_hash` values stay unchanged, while
//! reverse-reachability in [`DefGraph`] identifies affected `@test` functions.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use nsl_ast::block::{
    DatasetDef, DatatypeDef, DistillBlock, EndpointDef, GradBlock, KernelDef, QuantBlock,
    QuantGranularity, ServeBlock, TrainBlock, TrainSection,
};
use nsl_ast::decl::{
    Decorator, EnumDef, FnDef, FromImportStmt, ImportItems, ImportStmt, ModelMember, Param,
    StructDef,
};
use nsl_ast::expr::{Arg, ExprKind, FStringPart, SubscriptKind};
use nsl_ast::pattern::PatternKind;
use nsl_ast::stmt::{Block, StmtKind};
use nsl_ast::types::{DeviceExpr, DimExpr, DimValue, TypeExprKind};
use nsl_ast::{AstArena, ExprId, Module, PatternId, StmtId, SubscriptId, Symbol, TypeExprId};
use nsl_lexer::Interner;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct DefId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum DefKind {
    Fn,
    Test,
    Model,
    Struct,
    Enum,
    Const,
    Kernel,
    Dataset,
    Datatype,
    Train,
    Distill,
    Serve,
    Import,
    TopStmt,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct DefKey {
    pub kind: DefKind,
    pub name: String,
    pub ordinal: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedDefMeta {
    pub key: DefKey,
    pub sig_hash: [u8; 32],
    pub body_hash: [u8; 32],
}

#[derive(Debug, Clone)]
pub struct DefNode {
    pub id: DefId,
    pub key: DefKey,
    pub stmt_index: usize,
    pub is_test: bool,
    pub deps: Vec<DefId>,
    pub sig_deps: Vec<DefId>,
    pub local_sig_hash: [u8; 32],
    pub sig_hash: [u8; 32],
    pub body_hash: [u8; 32],
}

#[derive(Debug, Clone, Default)]
pub struct DefGraph {
    pub nodes: Vec<DefNode>,
    pub by_name: HashMap<String, Vec<DefId>>,
}

#[derive(Debug, Clone, Default)]
pub struct InvalidationPlan {
    pub dirty_defs: HashSet<DefId>,
    pub sig_changed_defs: HashSet<DefId>,
    pub clean_defs: HashSet<DefId>,
    pub dirty_tests: Vec<String>,
    pub clean_tests: Vec<String>,
}

pub fn hex32(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

impl DefGraph {
    pub fn build(module: &Module, interner: &Interner) -> Self {
        let arena = &module.arena;
        let stmts = arena.stmts(module.stmts);
        let mut nodes = Vec::with_capacity(stmts.len());
        let mut by_name: HashMap<String, Vec<DefId>> = HashMap::new();
        let mut ordinals: HashMap<(DefKind, String), u32> = HashMap::new();

        for (idx, &stmt_id) in stmts.iter().enumerate() {
            let (kind, name, is_test) = classify_stmt(arena, stmt_id, interner);
            let ord_entry = ordinals.entry((kind, name.clone())).or_insert(0);
            let ordinal = *ord_entry;
            *ord_entry += 1;

            let id = DefId(idx as u32);
            let key = DefKey { kind, name: name.clone(), ordinal };
            if !name.is_empty() {
                by_name.entry(name).or_default().push(id);
            }
            nodes.push(DefNode {
                id,
                key,
                stmt_index: idx,
                is_test,
                deps: Vec::new(),
                sig_deps: Vec::new(),
                local_sig_hash: [0u8; 32],
                sig_hash: [0u8; 32],
                body_hash: [0u8; 32],
            });
        }

        // Collect signature and body symbol references + local_sig_hash.
        let mut local_body_hashes: Vec<[u8; 32]> = Vec::with_capacity(stmts.len());
        for (idx, &stmt_id) in stmts.iter().enumerate() {
            let mut sig_syms = BTreeSet::new();
            let mut all_syms = BTreeSet::new();

            let mut sig_hasher = Sha256::new();
            hash_stmt_sig(arena, stmt_id, interner, &mut sig_hasher, &mut sig_syms);
            let local_sig: [u8; 32] = sig_hasher.finalize().into();

            let mut body_hasher = Sha256::new();
            hash_stmt_body(arena, stmt_id, interner, &mut body_hasher, &mut all_syms);
            let local_body: [u8; 32] = body_hasher.finalize().into();

            let resolve_syms = |syms: &BTreeSet<String>| -> Vec<DefId> {
                let mut ids = BTreeSet::new();
                for s in syms {
                    if let Some(list) = by_name.get(s) {
                        for &dep_id in list {
                            if dep_id.0 as usize != idx {
                                ids.insert(dep_id);
                            }
                        }
                    }
                }
                ids.into_iter().collect()
            };

            nodes[idx].local_sig_hash = local_sig;
            nodes[idx].sig_deps = resolve_syms(&sig_syms);
            nodes[idx].deps = resolve_syms(&all_syms);
            local_body_hashes.push(local_body);
        }

        // Transitive sig_hash fixpoint (bounded by nodes.len() + 1).
        for node in &mut nodes {
            node.sig_hash = node.local_sig_hash;
        }
        let max_iters = nodes.len().max(1) + 1;
        for _ in 0..max_iters {
            let mut changed = false;
            let prev: Vec<[u8; 32]> = nodes.iter().map(|n| n.sig_hash).collect();
            for node in &mut nodes {
                let mut h = Sha256::new();
                h.update(b"sig_v1");
                h.update(node.local_sig_hash);
                for &dep in &node.sig_deps {
                    h.update(&prev[dep.0 as usize]);
                }
                let next: [u8; 32] = h.finalize().into();
                if next != node.sig_hash {
                    node.sig_hash = next;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // Compute final body_hash combining local_body_hash + own sig_hash + direct deps' sig_hash.
        let sigs: Vec<[u8; 32]> = nodes.iter().map(|n| n.sig_hash).collect();
        for (idx, node) in nodes.iter_mut().enumerate() {
            let mut h = Sha256::new();
            h.update(b"body_v1");
            h.update(node.sig_hash);
            h.update(local_body_hashes[idx]);
            for &dep in &node.deps {
                h.update(nodes_key_tag(&sigs[dep.0 as usize]));
            }
            node.body_hash = h.finalize().into();
        }

        Self { nodes, by_name }
    }

    pub fn to_cached_meta(&self) -> Vec<CachedDefMeta> {
        self.nodes
            .iter()
            .map(|n| CachedDefMeta {
                key: n.key.clone(),
                sig_hash: n.sig_hash,
                body_hash: n.body_hash,
            })
            .collect()
    }

    /// Reverse-reachability: every node that directly or transitively depends
    /// on any node in `roots` (inclusive).
    pub fn reverse_reachable(&self, roots: &HashSet<DefId>) -> HashSet<DefId> {
        let mut rev: Vec<Vec<DefId>> = vec![Vec::new(); self.nodes.len()];
        for n in &self.nodes {
            for &dep in &n.deps {
                if let Some(slot) = rev.get_mut(dep.0 as usize) {
                    slot.push(n.id);
                }
            }
        }
        let mut visited = roots.clone();
        let mut q: VecDeque<DefId> = roots.iter().copied().collect();
        while let Some(cur) = q.pop_front() {
            if let Some(callers) = rev.get(cur.0 as usize) {
                for &caller in callers {
                    if visited.insert(caller) {
                        q.push_back(caller);
                    }
                }
            }
        }
        visited
    }

    /// Compute per-definition invalidation plan comparing `prev` cached
    /// metadata against `self`.
    pub fn diff(&self, prev: &[CachedDefMeta]) -> InvalidationPlan {
        let prev_map: HashMap<&DefKey, &CachedDefMeta> =
            prev.iter().map(|m| (&m.key, m)).collect();
        let mut dirty_defs = HashSet::new();
        let mut sig_changed_defs = HashSet::new();
        let mut clean_defs = HashSet::new();

        for node in &self.nodes {
            match prev_map.get(&node.key) {
                Some(old) => {
                    if old.sig_hash != node.sig_hash {
                        sig_changed_defs.insert(node.id);
                        dirty_defs.insert(node.id);
                    } else if old.body_hash != node.body_hash {
                        dirty_defs.insert(node.id);
                    } else {
                        clean_defs.insert(node.id);
                    }
                }
                None => {
                    sig_changed_defs.insert(node.id);
                    dirty_defs.insert(node.id);
                }
            }
        }

        // If any non-function top-level statement (imports/train/consts/etc.)
        // changed signature or appeared, mark affected dependents dirty.
        // For `@test` reachability, any test reachable from any dirty def
        // must re-run even when intermediate signatures didn't change.
        let affected_by_runtime = self.reverse_reachable(&dirty_defs);
        let mut dirty_tests = Vec::new();
        let mut clean_tests = Vec::new();
        for node in &self.nodes {
            if node.is_test {
                if affected_by_runtime.contains(&node.id) {
                    dirty_tests.push(node.key.name.clone());
                } else {
                    clean_tests.push(node.key.name.clone());
                }
            }
        }

        InvalidationPlan {
            dirty_defs,
            sig_changed_defs,
            clean_defs,
            dirty_tests,
            clean_tests,
        }
    }
}

#[inline]
fn nodes_key_tag(sig: &[u8; 32]) -> &[u8; 32] {
    sig
}

fn sym_str<'a>(interner: &'a Interner, s: Symbol) -> &'a str {
    interner.resolve(s.0).unwrap_or("")
}

fn classify_stmt(arena: &AstArena, mut stmt_id: StmtId, interner: &Interner) -> (DefKind, String, bool) {
    let mut is_test = false;
    while let StmtKind::Decorated { decorators, stmt } = *arena.stmt_kind(stmt_id) {
        for d in arena.decorators(decorators) {
            let syms = arena.symbols(d.name);
            if syms.len() == 1 && sym_str(interner, syms[0]) == "test" {
                is_test = true;
            }
        }
        stmt_id = stmt;
    }
    match *arena.stmt_kind(stmt_id) {
        StmtKind::FnDef(fd) => {
            let kind = if is_test { DefKind::Test } else { DefKind::Fn };
            (kind, sym_str(interner, fd.name).to_string(), is_test)
        }
        StmtKind::ModelDef(md) => (DefKind::Model, sym_str(interner, md.name).to_string(), false),
        StmtKind::StructDef(sd) => (DefKind::Struct, sym_str(interner, sd.name).to_string(), false),
        StmtKind::EnumDef(ed) => (DefKind::Enum, sym_str(interner, ed.name).to_string(), false),
        StmtKind::VarDecl { is_const: true, pattern, .. } => {
            let name = match *arena.pattern_kind(pattern) {
                PatternKind::Ident(s) => sym_str(interner, s).to_string(),
                _ => String::new(),
            };
            (DefKind::Const, name, false)
        }
        StmtKind::KernelDef(kd) => (DefKind::Kernel, sym_str(interner, kd.name).to_string(), false),
        StmtKind::DatasetDef(dd) => (DefKind::Dataset, sym_str(interner, dd.name).to_string(), false),
        StmtKind::DatatypeDef(dt) => (DefKind::Datatype, sym_str(interner, dt.name).to_string(), false),
        StmtKind::TrainBlock(_) => (DefKind::Train, String::new(), false),
        StmtKind::DistillBlock(_) => (DefKind::Distill, String::new(), false),
        StmtKind::ServeBlock(sb) => (DefKind::Serve, sym_str(interner, sb.name).to_string(), false),
        StmtKind::Import(_) | StmtKind::FromImport(_) => (DefKind::Import, String::new(), false),
        _ => (DefKind::TopStmt, String::new(), false),
    }
}

fn hash_tag(h: &mut Sha256, tag: &[u8]) {
    h.update((tag.len() as u32).to_le_bytes());
    h.update(tag);
}

fn hash_sym(h: &mut Sha256, interner: &Interner, sym: Symbol, syms: &mut BTreeSet<String>) {
    let s = sym_str(interner, sym);
    syms.insert(s.to_string());
    hash_tag(h, s.as_bytes());
}

fn hash_decorators(
    arena: &AstArena,
    decos: &[Decorator],
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    h.update((decos.len() as u32).to_le_bytes());
    for d in decos {
        let name_syms = arena.symbols(d.name);
        h.update((name_syms.len() as u32).to_le_bytes());
        for &s in name_syms {
            hash_sym(h, interner, s, syms);
        }
        match d.args {
            Some(args) => {
                h.update(&[1]);
                hash_args(arena, arena.args(args), interner, h, syms);
            }
            None => h.update(&[0]),
        }
    }
}

fn hash_params(
    arena: &AstArena,
    params: &[Param],
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    h.update((params.len() as u32).to_le_bytes());
    for p in params {
        hash_tag(h, sym_str(interner, p.name).as_bytes());
        h.update(&[p.is_variadic as u8]);
        match p.type_ann {
            Some(t) => {
                h.update(&[1]);
                hash_type_expr(arena, t, interner, h, syms);
            }
            None => h.update(&[0]),
        }
        match p.default {
            Some(e) => {
                h.update(&[1]);
                hash_expr(arena, e, interner, h, syms);
            }
            None => h.update(&[0]),
        }
    }
}

fn hash_fn_sig(
    arena: &AstArena,
    f: &FnDef,
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    hash_tag(h, b"fn_sig");
    hash_tag(h, sym_str(interner, f.name).as_bytes());
    hash_params(arena, arena.params(f.params), interner, h, syms);
    match f.return_type {
        Some(t) => {
            h.update(&[1]);
            hash_type_expr(arena, t, interner, h, syms);
        }
        None => h.update(&[0]),
    }
    let needs = arena.symbols(f.needs);
    h.update((needs.len() as u32).to_le_bytes());
    for &n in needs {
        hash_tag(h, sym_str(interner, n).as_bytes());
    }
    let fails = arena.types(f.fails);
    h.update((fails.len() as u32).to_le_bytes());
    for &err in fails {
        hash_type_expr(arena, err, interner, h, syms);
    }
}

fn hash_stmt_sig(
    arena: &AstArena,
    stmt_id: StmtId,
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    match *arena.stmt_kind(stmt_id) {
        StmtKind::Decorated { decorators, stmt } => {
            hash_tag(h, b"decorated_sig");
            hash_decorators(arena, arena.decorators(decorators), interner, h, syms);
            hash_stmt_sig(arena, stmt, interner, h, syms);
        }
        StmtKind::FnDef(f) => hash_fn_sig(arena, &f, interner, h, syms),
        StmtKind::ModelDef(m) => {
            hash_tag(h, b"model_sig");
            hash_tag(h, sym_str(interner, m.name).as_bytes());
            hash_params(arena, arena.params(m.params), interner, h, syms);
            let members = arena.model_members(m.members);
            h.update((members.len() as u32).to_le_bytes());
            for mem in members {
                match *mem {
                    ModelMember::LayerDecl { modifier, name, type_ann, init, .. } => {
                        h.update(&[0, modifier as u8]);
                        hash_tag(h, sym_str(interner, name).as_bytes());
                        hash_type_expr(arena, type_ann, interner, h, syms);
                        if let Some(e) = init {
                            h.update(&[1]);
                            hash_expr(arena, e, interner, h, syms);
                        } else {
                            h.update(&[0]);
                        }
                    }
                    ModelMember::Method(f, decos) => {
                        h.update(&[1]);
                        hash_decorators(arena, arena.decorators(decos), interner, h, syms);
                        hash_fn_sig(arena, &f, interner, h, syms);
                    }
                }
            }
        }
        StmtKind::StructDef(s) => {
            hash_tag(h, b"struct_sig");
            hash_tag(h, sym_str(interner, s.name).as_bytes());
            for f in arena.struct_fields(s.fields) {
                hash_tag(h, sym_str(interner, f.name).as_bytes());
                hash_type_expr(arena, f.type_ann, interner, h, syms);
            }
        }
        StmtKind::EnumDef(e) => {
            hash_tag(h, b"enum_sig");
            hash_tag(h, sym_str(interner, e.name).as_bytes());
            for v in arena.enum_variants(e.variants) {
                hash_tag(h, sym_str(interner, v.name).as_bytes());
                for &t in arena.types(v.fields) {
                    hash_type_expr(arena, t, interner, h, syms);
                }
            }
        }
        StmtKind::KernelDef(k) => {
            hash_tag(h, b"kernel_sig");
            hash_tag(h, sym_str(interner, k.name).as_bytes());
            hash_decorators(arena, arena.decorators(k.decorators), interner, h, syms);
            hash_params(arena, arena.params(k.params), interner, h, syms);
            if let Some(t) = k.return_type {
                hash_type_expr(arena, t, interner, h, syms);
            }
        }
        _ => {
            // Other top-level statements (const, import, train, etc.) tie signature to statement AST.
            hash_stmt_body(arena, stmt_id, interner, h, syms);
        }
    }
}

fn hash_stmt_body(
    arena: &AstArena,
    stmt_id: StmtId,
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    match *arena.stmt_kind(stmt_id) {
        StmtKind::Decorated { decorators, stmt } => {
            hash_tag(h, b"decorated");
            hash_decorators(arena, arena.decorators(decorators), interner, h, syms);
            hash_stmt_body(arena, stmt, interner, h, syms);
        }
        StmtKind::VarDecl { is_const, pattern, type_ann, value } => {
            hash_tag(h, b"vardecl");
            h.update(&[is_const as u8]);
            hash_pattern(arena, pattern, interner, h, syms);
            if let Some(t) = type_ann {
                h.update(&[1]);
                hash_type_expr(arena, t, interner, h, syms);
            } else {
                h.update(&[0]);
            }
            if let Some(v) = value {
                h.update(&[1]);
                hash_expr(arena, v, interner, h, syms);
            } else {
                h.update(&[0]);
            }
        }
        StmtKind::Assign { target, op, value } => {
            hash_tag(h, b"assign");
            h.update(&[op as u8]);
            hash_expr(arena, target, interner, h, syms);
            hash_expr(arena, value, interner, h, syms);
        }
        StmtKind::FnDef(f) => {
            hash_fn_sig(arena, &f, interner, h, syms);
            hash_block(arena, &f.body, interner, h, syms);
        }
        StmtKind::ModelDef(m) => {
            hash_tag(h, b"model_body");
            hash_tag(h, sym_str(interner, m.name).as_bytes());
            hash_params(arena, arena.params(m.params), interner, h, syms);
            for mem in arena.model_members(m.members) {
                match *mem {
                    ModelMember::LayerDecl { modifier, name, type_ann, init, .. } => {
                        h.update(&[0, modifier as u8]);
                        hash_tag(h, sym_str(interner, name).as_bytes());
                        hash_type_expr(arena, type_ann, interner, h, syms);
                        if let Some(e) = init {
                            hash_expr(arena, e, interner, h, syms);
                        }
                    }
                    ModelMember::Method(f, decos) => {
                        h.update(&[1]);
                        hash_decorators(arena, arena.decorators(decos), interner, h, syms);
                        hash_fn_sig(arena, &f, interner, h, syms);
                        hash_block(arena, &f.body, interner, h, syms);
                    }
                }
            }
        }
        StmtKind::StructDef(s) => hash_struct_def(arena, &s, interner, h, syms),
        StmtKind::EnumDef(e) => hash_enum_def(arena, &e, interner, h, syms),
        StmtKind::TrainBlock(tb) => hash_train_block(arena, &tb, interner, h, syms),
        StmtKind::DistillBlock(db) => hash_distill_block(arena, &db, interner, h, syms),
        StmtKind::QuantBlock(qb) => hash_quant_block(arena, &qb, interner, h, syms),
        StmtKind::KernelDef(kd) => hash_kernel_def(arena, &kd, interner, h, syms),
        StmtKind::DatasetDef(dd) => hash_dataset_def(arena, &dd, interner, h, syms),
        StmtKind::DatatypeDef(dt) => hash_datatype_def(arena, &dt, interner, h, syms),
        StmtKind::ServeBlock(sb) => hash_serve_block(arena, &sb, interner, h, syms),
        StmtKind::GradBlock(gb) => hash_grad_block(arena, &gb, interner, h, syms),
        StmtKind::If { condition, then_block, elif_clauses, else_block } => {
            hash_tag(h, b"if");
            hash_expr(arena, condition, interner, h, syms);
            hash_block(arena, &then_block, interner, h, syms);
            let elifs = arena.elifs(elif_clauses);
            h.update((elifs.len() as u32).to_le_bytes());
            for (c, b) in elifs {
                hash_expr(arena, *c, interner, h, syms);
                hash_block(arena, b, interner, h, syms);
            }
            if let Some(b) = else_block {
                h.update(&[1]);
                hash_block(arena, &b, interner, h, syms);
            } else {
                h.update(&[0]);
            }
        }
        StmtKind::For { pattern, iterable, body } => {
            hash_tag(h, b"for");
            hash_pattern(arena, pattern, interner, h, syms);
            hash_expr(arena, iterable, interner, h, syms);
            hash_block(arena, &body, interner, h, syms);
        }
        StmtKind::While { condition, body } => {
            hash_tag(h, b"while");
            hash_expr(arena, condition, interner, h, syms);
            hash_block(arena, &body, interner, h, syms);
        }
        StmtKind::WhileLet { pattern, expr, body } => {
            hash_tag(h, b"while_let");
            hash_pattern(arena, pattern, interner, h, syms);
            hash_expr(arena, expr, interner, h, syms);
            hash_block(arena, &body, interner, h, syms);
        }
        StmtKind::Match { subject, arms } => {
            hash_tag(h, b"match");
            hash_expr(arena, subject, interner, h, syms);
            for arm in arena.match_arms(arms) {
                hash_pattern(arena, arm.pattern, interner, h, syms);
                if let Some(g) = arm.guard {
                    h.update(&[1]);
                    hash_expr(arena, g, interner, h, syms);
                } else {
                    h.update(&[0]);
                }
                hash_block(arena, &arm.body, interner, h, syms);
            }
        }
        StmtKind::Return(e) => {
            hash_tag(h, b"return");
            if let Some(e) = e {
                h.update(&[1]);
                hash_expr(arena, e, interner, h, syms);
            } else {
                h.update(&[0]);
            }
        }
        StmtKind::Break => hash_tag(h, b"break"),
        StmtKind::Continue => hash_tag(h, b"continue"),
        StmtKind::Import(imp) => hash_import(arena, &imp, interner, h),
        StmtKind::FromImport(fimp) => hash_from_import(arena, &fimp, interner, h),
        StmtKind::Fail(error) => {
            hash_tag(h, b"fail");
            hash_expr(arena, error, interner, h, syms);
        }
        StmtKind::Provide { providers, body } => {
            hash_tag(h, b"provide");
            let provs = arena.providers(providers);
            h.update((provs.len() as u32).to_le_bytes());
            for p in provs {
                hash_tag(h, sym_str(interner, p.name).as_bytes());
                hash_args(arena, arena.args(p.args), interner, h, syms);
            }
            hash_block(arena, &body, interner, h, syms);
        }
        StmtKind::WithGrad { enabled, body } => {
            hash_tag(h, b"with_grad");
            h.update(&[enabled as u8]);
            hash_block(arena, &body, interner, h, syms);
        }
        StmtKind::Expr(e) => {
            hash_tag(h, b"expr_stmt");
            hash_expr(arena, e, interner, h, syms);
        }
    }
}

fn hash_struct_def(
    arena: &AstArena,
    s: &StructDef,
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    hash_tag(h, b"struct");
    hash_tag(h, sym_str(interner, s.name).as_bytes());
    for f in arena.struct_fields(s.fields) {
        hash_tag(h, sym_str(interner, f.name).as_bytes());
        hash_type_expr(arena, f.type_ann, interner, h, syms);
    }
}

fn hash_enum_def(
    arena: &AstArena,
    e: &EnumDef,
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    hash_tag(h, b"enum");
    hash_tag(h, sym_str(interner, e.name).as_bytes());
    for v in arena.enum_variants(e.variants) {
        hash_tag(h, sym_str(interner, v.name).as_bytes());
        for &t in arena.types(v.fields) {
            hash_type_expr(arena, t, interner, h, syms);
        }
    }
}

fn hash_import(arena: &AstArena, imp: &ImportStmt, interner: &Interner, h: &mut Sha256) {
    hash_tag(h, b"import");
    for &s in arena.symbols(imp.path) {
        hash_tag(h, sym_str(interner, s).as_bytes());
    }
    hash_import_items(arena, imp.items, interner, h);
    if let Some(a) = imp.alias {
        hash_tag(h, sym_str(interner, a).as_bytes());
    }
}

fn hash_from_import(arena: &AstArena, fimp: &FromImportStmt, interner: &Interner, h: &mut Sha256) {
    hash_tag(h, b"from_import");
    for &s in arena.symbols(fimp.module_path) {
        hash_tag(h, sym_str(interner, s).as_bytes());
    }
    hash_import_items(arena, fimp.items, interner, h);
}

fn hash_import_items(arena: &AstArena, items: ImportItems, interner: &Interner, h: &mut Sha256) {
    match items {
        ImportItems::Module => h.update(&[0]),
        ImportItems::Glob => h.update(&[1]),
        ImportItems::Named(sl) => {
            h.update(&[2]);
            for item in arena.import_items(sl) {
                hash_tag(h, sym_str(interner, item.name).as_bytes());
                if let Some(a) = item.alias {
                    h.update(&[1]);
                    hash_tag(h, sym_str(interner, a).as_bytes());
                } else {
                    h.update(&[0]);
                }
            }
        }
    }
}

fn hash_train_block(
    arena: &AstArena,
    tb: &TrainBlock,
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    hash_tag(h, b"train");
    hash_args(arena, arena.args(tb.config), interner, h, syms);
    hash_train_sections(arena, arena.train_sections(tb.sections), interner, h, syms);
}

fn hash_distill_block(
    arena: &AstArena,
    db: &DistillBlock,
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    hash_tag(h, b"distill");
    hash_args(arena, arena.args(db.config), interner, h, syms);
    hash_args(arena, arena.args(db.loss), interner, h, syms);
    hash_train_sections(arena, arena.train_sections(db.sections), interner, h, syms);
}

fn hash_train_sections(
    arena: &AstArena,
    sections: &[TrainSection],
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    h.update((sections.len() as u32).to_le_bytes());
    for sec in sections {
        match *sec {
            TrainSection::Data(stmts) => {
                h.update(&[0]);
                for &s in arena.stmts(stmts) {
                    hash_stmt_body(arena, s, interner, h, syms);
                }
            }
            TrainSection::Optimizer(e) => {
                h.update(&[1]);
                hash_expr(arena, e, interner, h, syms);
            }
            TrainSection::Scheduler(e) => {
                h.update(&[2]);
                hash_expr(arena, e, interner, h, syms);
            }
            TrainSection::Distribute(e) => {
                h.update(&[3]);
                hash_expr(arena, e, interner, h, syms);
            }
            TrainSection::Step { param, body } => {
                h.update(&[4]);
                hash_tag(h, sym_str(interner, param).as_bytes());
                hash_block(arena, &body, interner, h, syms);
            }
            TrainSection::Eval { param, body } => {
                h.update(&[5]);
                hash_tag(h, sym_str(interner, param).as_bytes());
                hash_block(arena, &body, interner, h, syms);
            }
            TrainSection::Callbacks(cbs) => {
                h.update(&[6]);
                for cb in arena.callbacks(cbs) {
                    hash_tag(h, sym_str(interner, cb.name).as_bytes());
                    hash_block(arena, &cb.body, interner, h, syms);
                }
            }
            TrainSection::Stmt(s) => {
                h.update(&[7]);
                hash_stmt_body(arena, s, interner, h, syms);
            }
        }
    }
}

fn hash_quant_block(arena: &AstArena, qb: &QuantBlock, interner: &Interner, h: &mut Sha256, syms: &mut BTreeSet<String>) {
    hash_tag(h, b"quant");
    hash_tag(h, sym_str(interner, qb.name).as_bytes());
    hash_sym(h, interner, qb.source, syms);
    if let Some(d) = qb.default_dtype {
        h.update(&[1, d as u8]);
    } else {
        h.update(&[0]);
    }
    match qb.default_granularity {
        Some(QuantGranularity::PerTensor) => h.update(&[1]),
        Some(QuantGranularity::PerChannel(c)) => {
            h.update(&[2]);
            h.update(c.to_le_bytes());
        }
        Some(QuantGranularity::PerGroup(a, b)) => {
            h.update(&[3]);
            h.update(a.to_le_bytes());
            h.update(b.to_le_bytes());
        }
        None => h.update(&[0]),
    }
    for &id in arena.strs(qb.exclude) {
        hash_tag(h, arena.str(id).as_bytes());
    }
    if let Some(cal) = qb.calibration {
        h.update(&[1]);
        hash_sym(h, interner, cal.data, syms);
        h.update(cal.samples.to_le_bytes());
    } else {
        h.update(&[0]);
    }
}

fn hash_kernel_def(
    arena: &AstArena,
    kd: &KernelDef,
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    hash_tag(h, b"kernel");
    hash_tag(h, sym_str(interner, kd.name).as_bytes());
    hash_decorators(arena, arena.decorators(kd.decorators), interner, h, syms);
    hash_params(arena, arena.params(kd.params), interner, h, syms);
    if let Some(t) = kd.return_type {
        hash_type_expr(arena, t, interner, h, syms);
    }
    hash_block(arena, &kd.body, interner, h, syms);
}

fn hash_dataset_def(
    arena: &AstArena,
    dd: &DatasetDef,
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    hash_tag(h, b"dataset");
    hash_tag(h, sym_str(interner, dd.name).as_bytes());
    hash_expr(arena, dd.source, interner, h, syms);
    for kv in arena.kvs(dd.body) {
        hash_tag(h, sym_str(interner, kv.key).as_bytes());
        hash_expr(arena, kv.value, interner, h, syms);
    }
}

fn hash_datatype_def(
    arena: &AstArena,
    dt: &DatatypeDef,
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    hash_tag(h, b"datatype");
    hash_tag(h, sym_str(interner, dt.name).as_bytes());
    h.update(&[dt.bits.unwrap_or(0)]);
    h.update(dt.block_size.unwrap_or(0).to_le_bytes());
    for m in arena.datatype_methods(dt.methods) {
        h.update(&[m.kind as u8]);
        hash_params(arena, arena.params(m.params), interner, h, syms);
        if let Some(t) = m.return_type {
            hash_type_expr(arena, t, interner, h, syms);
        }
        for &s in arena.stmts(m.body) {
            hash_stmt_body(arena, s, interner, h, syms);
        }
    }
}

fn hash_serve_block(
    arena: &AstArena,
    sb: &ServeBlock,
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    hash_tag(h, b"serve");
    hash_tag(h, sym_str(interner, sb.name).as_bytes());
    for c in arena.serve_configs(sb.config) {
        hash_tag(h, sym_str(interner, c.key).as_bytes());
        if let Some(t) = c.type_ann {
            hash_type_expr(arena, t, interner, h, syms);
        }
        hash_expr(arena, c.value, interner, h, syms);
    }
    for sub in arena.serve_sub_blocks(sb.sub_blocks) {
        hash_tag(h, sym_str(interner, sub.key).as_bytes());
        for c in arena.serve_configs(sub.entries) {
            hash_tag(h, sym_str(interner, c.key).as_bytes());
            if let Some(t) = c.type_ann {
                hash_type_expr(arena, t, interner, h, syms);
            }
            hash_expr(arena, c.value, interner, h, syms);
        }
    }
    for ep in arena.endpoints(sb.endpoints) {
        let ep_ref: &EndpointDef = ep;
        hash_tag(h, sym_str(interner, ep_ref.name).as_bytes());
        hash_params(arena, arena.params(ep_ref.params), interner, h, syms);
        if let Some(t) = ep_ref.return_type {
            hash_type_expr(arena, t, interner, h, syms);
        }
        hash_block(arena, &ep_ref.body, interner, h, syms);
    }
}

fn hash_grad_block(
    arena: &AstArena,
    gb: &GradBlock,
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    hash_tag(h, b"grad");
    if let Some(p) = gb.outputs {
        hash_pattern(arena, p, interner, h, syms);
    }
    hash_expr(arena, gb.targets, interner, h, syms);
    hash_block(arena, &gb.body, interner, h, syms);
}

fn hash_block(
    arena: &AstArena,
    block: &Block,
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    let stmts = arena.stmts(block.stmts);
    h.update((stmts.len() as u32).to_le_bytes());
    for &s in stmts {
        hash_stmt_body(arena, s, interner, h, syms);
    }
}

fn hash_args(
    arena: &AstArena,
    args: &[Arg],
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    h.update((args.len() as u32).to_le_bytes());
    for a in args {
        if let Some(name) = a.name {
            h.update(&[1]);
            hash_tag(h, sym_str(interner, name).as_bytes());
        } else {
            h.update(&[0]);
        }
        hash_expr(arena, a.value, interner, h, syms);
    }
}

fn hash_expr(
    arena: &AstArena,
    expr_id: ExprId,
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    match *arena.expr_kind(expr_id) {
        ExprKind::IntLiteral(v) => {
            h.update(&[0]);
            h.update(v.to_le_bytes());
        }
        ExprKind::FloatLiteral(v) => {
            h.update(&[1]);
            h.update(v.to_bits().to_le_bytes());
        }
        ExprKind::StringLiteral(s) => {
            h.update(&[2]);
            hash_tag(h, arena.str(s).as_bytes());
        }
        ExprKind::FString(parts) => {
            h.update(&[3]);
            for p in arena.fstring_parts(parts) {
                match *p {
                    FStringPart::Text(s) => {
                        h.update(&[0]);
                        hash_tag(h, arena.str(s).as_bytes());
                    }
                    FStringPart::Expr(e) => {
                        h.update(&[1]);
                        hash_expr(arena, e, interner, h, syms);
                    }
                    FStringPart::Spec(s) => {
                        h.update(&[2]);
                        hash_tag(h, arena.str(s).as_bytes());
                    }
                }
            }
        }
        ExprKind::BoolLiteral(b) => h.update(&[4, b as u8]),
        ExprKind::NoneLiteral => h.update(&[5]),
        ExprKind::ListLiteral(es) => {
            h.update(&[6]);
            let items = arena.exprs(es);
            h.update((items.len() as u32).to_le_bytes());
            for &e in items {
                hash_expr(arena, e, interner, h, syms);
            }
        }
        ExprKind::TupleLiteral(es) => {
            h.update(&[7]);
            let items = arena.exprs(es);
            h.update((items.len() as u32).to_le_bytes());
            for &e in items {
                hash_expr(arena, e, interner, h, syms);
            }
        }
        ExprKind::DictLiteral(ps) => {
            h.update(&[8]);
            let pairs = arena.pair_exprs(ps);
            h.update((pairs.len() as u32).to_le_bytes());
            for &(k, v) in pairs {
                hash_expr(arena, k, interner, h, syms);
                hash_expr(arena, v, interner, h, syms);
            }
        }
        ExprKind::ListComp { element, generators } => {
            h.update(&[9]);
            hash_expr(arena, element, interner, h, syms);
            for g in arena.comp_gens(generators) {
                hash_pattern(arena, g.pattern, interner, h, syms);
                hash_expr(arena, g.iterable, interner, h, syms);
                for &c in arena.exprs(g.conditions) {
                    hash_expr(arena, c, interner, h, syms);
                }
            }
        }
        ExprKind::Ident(s) => {
            h.update(&[10]);
            hash_sym(h, interner, s, syms);
        }
        ExprKind::SelfRef => h.update(&[11]),
        ExprKind::BinaryOp { left, op, right } => {
            h.update(&[12, op as u8]);
            hash_expr(arena, left, interner, h, syms);
            hash_expr(arena, right, interner, h, syms);
        }
        ExprKind::UnaryOp { op, operand } => {
            h.update(&[13, op as u8]);
            hash_expr(arena, operand, interner, h, syms);
        }
        ExprKind::Pipe { left, right } => {
            h.update(&[14]);
            hash_expr(arena, left, interner, h, syms);
            hash_expr(arena, right, interner, h, syms);
        }
        ExprKind::MemberAccess { object, member } => {
            h.update(&[15]);
            hash_expr(arena, object, interner, h, syms);
            hash_tag(h, sym_str(interner, member).as_bytes());
        }
        ExprKind::Subscript { object, index } => {
            h.update(&[16]);
            hash_expr(arena, object, interner, h, syms);
            hash_subscript(arena, index, interner, h, syms);
        }
        ExprKind::Call { callee, args } => {
            h.update(&[17]);
            hash_expr(arena, callee, interner, h, syms);
            hash_args(arena, arena.args(args), interner, h, syms);
        }
        ExprKind::Lambda { params, body } => {
            h.update(&[18]);
            for p in arena.lambda_params(params) {
                hash_tag(h, sym_str(interner, p.name).as_bytes());
                if let Some(t) = p.type_ann {
                    hash_type_expr(arena, t, interner, h, syms);
                }
            }
            hash_expr(arena, body, interner, h, syms);
        }
        ExprKind::IfExpr { condition, then_expr, else_expr } => {
            h.update(&[19]);
            hash_expr(arena, condition, interner, h, syms);
            hash_expr(arena, then_expr, interner, h, syms);
            hash_expr(arena, else_expr, interner, h, syms);
        }
        ExprKind::BlockExpr(b) => {
            h.update(&[20]);
            hash_block(arena, &b, interner, h, syms);
        }
        ExprKind::Range { start, end, inclusive } => {
            h.update(&[21, inclusive as u8]);
            if let Some(s) = start {
                h.update(&[1]);
                hash_expr(arena, s, interner, h, syms);
            } else {
                h.update(&[0]);
            }
            if let Some(e) = end {
                h.update(&[1]);
                hash_expr(arena, e, interner, h, syms);
            } else {
                h.update(&[0]);
            }
        }
        ExprKind::TryPropagate(expr) => {
            h.update(&[24]);
            hash_expr(arena, expr, interner, h, syms);
        }
        ExprKind::Catch { expr, arms } => {
            h.update(&[25]);
            hash_expr(arena, expr, interner, h, syms);
            let arms = arena.catch_arms(arms);
            h.update((arms.len() as u32).to_le_bytes());
            for arm in arms {
                hash_pattern(arena, arm.pattern, interner, h, syms);
                hash_expr(arena, arm.body, interner, h, syms);
            }
        }
        ExprKind::Coalesce { lhs, rhs } => {
            h.update(&[26]);
            hash_expr(arena, lhs, interner, h, syms);
            hash_expr(arena, rhs, interner, h, syms);
        }
        ExprKind::Paren(inner) => {
            h.update(&[22]);
            hash_expr(arena, inner, interner, h, syms);
        }
        ExprKind::Error => h.update(&[23]),
    }
}

fn hash_subscript(
    arena: &AstArena,
    sub: SubscriptId,
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    match *arena.subscript(sub) {
        SubscriptKind::Index(e) => {
            h.update(&[0]);
            hash_expr(arena, e, interner, h, syms);
        }
        SubscriptKind::Slice { lower, upper, step } => {
            h.update(&[1]);
            for opt in [lower, upper, step] {
                if let Some(e) = opt {
                    h.update(&[1]);
                    hash_expr(arena, e, interner, h, syms);
                } else {
                    h.update(&[0]);
                }
            }
        }
        SubscriptKind::MultiDim(sl) => {
            h.update(&[2]);
            for &s in arena.subscript_slice(sl) {
                hash_subscript(arena, s, interner, h, syms);
            }
        }
    }
}

fn hash_pattern(
    arena: &AstArena,
    pat: PatternId,
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    match *arena.pattern_kind(pat) {
        PatternKind::Ident(s) => {
            h.update(&[0]);
            hash_tag(h, sym_str(interner, s).as_bytes());
        }
        PatternKind::Wildcard => h.update(&[1]),
        PatternKind::Literal(e) => {
            h.update(&[2]);
            hash_expr(arena, e, interner, h, syms);
        }
        PatternKind::Tuple(ps) | PatternKind::List(ps) | PatternKind::Or(ps) => {
            h.update(&[3]);
            for &p in arena.patterns(ps) {
                hash_pattern(arena, p, interner, h, syms);
            }
        }
        PatternKind::Constructor { path, args } => {
            h.update(&[4]);
            for &s in arena.symbols(path) {
                hash_sym(h, interner, s, syms);
            }
            for &p in arena.patterns(args) {
                hash_pattern(arena, p, interner, h, syms);
            }
        }
        PatternKind::Rest(opt) => {
            h.update(&[5]);
            if let Some(s) = opt {
                hash_tag(h, sym_str(interner, s).as_bytes());
            }
        }
    }
}

fn hash_type_expr(
    arena: &AstArena,
    ty: TypeExprId,
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    match *arena.type_kind(ty) {
        TypeExprKind::Named(s) => {
            h.update(&[0]);
            hash_sym(h, interner, s, syms);
        }
        TypeExprKind::Generic { name, args } => {
            h.update(&[1]);
            hash_sym(h, interner, name, syms);
            for &a in arena.types(args) {
                hash_type_expr(arena, a, interner, h, syms);
            }
        }
        TypeExprKind::Tensor { shape, dtype, device } => {
            h.update(&[2]);
            hash_dims(arena, arena.dims(shape), interner, h, syms);
            hash_tag(h, sym_str(interner, dtype).as_bytes());
            hash_device(arena, device, interner, h, syms);
        }
        TypeExprKind::Tuple(ts) => {
            h.update(&[5]);
            for &t in arena.types(ts) {
                hash_type_expr(arena, t, interner, h, syms);
            }
        }
        TypeExprKind::Function { params, ret } => {
            h.update(&[6]);
            for &t in arena.types(params) {
                hash_type_expr(arena, t, interner, h, syms);
            }
            hash_type_expr(arena, ret, interner, h, syms);
        }
        TypeExprKind::FixedArray { element_type, size } => {
            h.update(&[7]);
            hash_type_expr(arena, element_type, interner, h, syms);
            h.update(size.to_le_bytes());
        }
        TypeExprKind::Borrow(inner) => {
            h.update(&[8]);
            hash_type_expr(arena, inner, interner, h, syms);
        }
        TypeExprKind::Wildcard => h.update(&[9]),
    }
}

fn hash_dims(
    _arena: &AstArena,
    dims: &[DimExpr],
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    h.update((dims.len() as u32).to_le_bytes());
    for d in dims {
        match *d {
            DimExpr::Concrete(v) => {
                h.update(&[0]);
                h.update(v.to_le_bytes());
            }
            DimExpr::Symbolic(s) => {
                h.update(&[1]);
                hash_sym(h, interner, s, syms);
            }
            DimExpr::Named { name, value } => {
                h.update(&[2]);
                hash_tag(h, sym_str(interner, name).as_bytes());
                match value {
                    DimValue::Int(v) => {
                        h.update(&[0]);
                        h.update(v.to_le_bytes());
                    }
                }
            }
            DimExpr::Bounded { name, upper_bound } => {
                h.update(&[3]);
                hash_sym(h, interner, name, syms);
                h.update(upper_bound.to_le_bytes());
            }
            DimExpr::Wildcard => h.update(&[4]),
        }
    }
}

fn hash_device(
    arena: &AstArena,
    dev: Option<DeviceExpr>,
    interner: &Interner,
    h: &mut Sha256,
    syms: &mut BTreeSet<String>,
) {
    match dev {
        None => h.update(&[0]),
        Some(DeviceExpr::Cpu) => h.update(&[1]),
        Some(DeviceExpr::Metal) => h.update(&[2]),
        Some(DeviceExpr::Cuda(opt)) => {
            h.update(&[3]);
            if let Some(e) = opt {
                h.update(&[1]);
                hash_expr(arena, e, interner, h, syms);
            } else {
                h.update(&[0]);
            }
        }
        Some(DeviceExpr::Rocm(opt)) => {
            h.update(&[4]);
            if let Some(e) = opt {
                h.update(&[1]);
                hash_expr(arena, e, interner, h, syms);
            } else {
                h.update(&[0]);
            }
        }
        Some(DeviceExpr::Npu(s)) => {
            h.update(&[5]);
            hash_tag(h, sym_str(interner, s).as_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsl_errors::FileId;

    fn build_graph(src: &str) -> DefGraph {
        let mut interner = Interner::new();
        let (tokens, lex_diags) = nsl_lexer::tokenize(src, FileId(0), &mut interner);
        assert!(lex_diags.is_empty(), "lex errors: {lex_diags:?}");
        let parsed = nsl_parser::parse(&tokens, &mut interner);
        assert!(parsed.diagnostics.is_empty(), "parse errors: {:?}", parsed.diagnostics);
        DefGraph::build(&parsed.module, &interner)
    }

    #[test]
    fn whitespace_and_comments_do_not_invalidate_hashes() {
        let src_a = r#"
fn helper(x: int) -> int:
    return x + 1

fn caller(y: int) -> int:
    return helper(y) * 2
"#;
        let src_b = r#"
# Leading comment inserted here

fn helper(x: int) -> int:
    # comment inside body
    return x + 1


# shifted line numbers below
fn caller(y: int) -> int:
    return helper(y) * 2
"#;
        let g_a = build_graph(src_a);
        let g_b = build_graph(src_b);
        let diff = g_b.diff(&g_a.to_cached_meta());
        assert!(diff.dirty_defs.is_empty(), "expected no dirty defs: {diff:?}");
        assert!(diff.sig_changed_defs.is_empty());
    }

    #[test]
    fn body_only_edit_invalidates_only_edited_def_and_affected_tests() {
        let src_a = r#"
fn helper_a(x: int) -> int:
    return x + 1

fn helper_b(x: int) -> int:
    return x + 2

fn caller_a(x: int) -> int:
    return helper_a(x)

@test
fn test_a() -> int:
    let v = caller_a(1)
    return v

@test
fn test_b() -> int:
    let v = helper_b(1)
    return v
"#;
        // 1-line body edit inside helper_a; signature unchanged.
        let src_b = src_a.replace("return x + 1", "return x + 10");
        let g_a = build_graph(src_a);
        let g_b = build_graph(&src_b);
        let diff = g_b.diff(&g_a.to_cached_meta());

        assert!(diff.sig_changed_defs.is_empty());
        assert_eq!(diff.dirty_defs.len(), 1);
        let dirty_id = *diff.dirty_defs.iter().next().unwrap();
        assert_eq!(g_b.nodes[dirty_id.0 as usize].key.name, "helper_a");
        assert_eq!(diff.dirty_tests, vec!["test_a".to_string()]);
        assert_eq!(diff.clean_tests, vec!["test_b".to_string()]);
    }

    #[test]
    fn signature_edit_invalidates_def_and_callers() {
        let src_a = r#"
fn helper(x: int) -> int:
    return x + 1

fn caller(x: int) -> int:
    return helper(x)
"#;
        let src_b = r#"
fn helper(x: float) -> float:
    return x + 1.0

fn caller(x: int) -> int:
    return helper(x)
"#;
        let g_a = build_graph(src_a);
        let g_b = build_graph(src_b);
        let diff = g_b.diff(&g_a.to_cached_meta());
        let dirty_names: BTreeSet<String> = diff
            .dirty_defs
            .iter()
            .map(|id| g_b.nodes[id.0 as usize].key.name.clone())
            .collect();
        assert!(dirty_names.contains("helper"));
        assert!(dirty_names.contains("caller"));
    }
}
