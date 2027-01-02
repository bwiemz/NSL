//! Per-definition `.nsl-cache/v1/` incremental compilation & test cache.
//!
//! Stores content-hashed semantic metadata and split Cranelift object files
//! under `<file_parent>/.nsl-cache/v1/<target_and_features>/` so 1-line body
//! edits re-check, re-lower, and re-run only affected definitions and `@test`s.

use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use nsl_codegen::incremental::{
    compile_def_fn_object, compile_harness_object, eligible_def_fn_names, options_fingerprint,
    HarnessMode,
};
use nsl_codegen::{CodegenError, CompileOptions};
use nsl_lexer::Interner;
use nsl_semantic::checker::TypeMap;
use nsl_semantic::incremental::{hex32, CachedDefMeta, DefGraph, DefKey, DefKind};

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct CachedCheckRecord {
    pub(crate) graph: Vec<CachedDefMeta>,
    pub(crate) linear_types: bool,
    pub(crate) clean: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct CachedBuildMeta {
    pub(crate) graph: Vec<CachedDefMeta>,
    pub(crate) split_fns: Vec<String>,
    pub(crate) harness_hash: String,
    pub(crate) test_fns: Vec<String>,
    pub(crate) passed_tests: Vec<String>,
}

pub(crate) struct SplitObjectsResult {
    pub(crate) obj_paths: Vec<PathBuf>,
    pub(crate) test_fns: Vec<String>,
    pub(crate) dirty_tests: HashSet<String>,
    pub(crate) prev_passed_tests: HashSet<String>,
    pub(crate) rebuilt_harness: bool,
    meta_path: PathBuf,
    graph_meta: Vec<CachedDefMeta>,
    split_fns: Vec<String>,
    harness_hash: String,
}

impl SplitObjectsResult {
    pub(crate) fn save_meta(&self, passed_tests: &[String]) {
        let meta = CachedBuildMeta {
            graph: self.graph_meta.clone(),
            split_fns: self.split_fns.clone(),
            harness_hash: self.harness_hash.clone(),
            test_fns: self.test_fns.clone(),
            passed_tests: passed_tests.to_vec(),
        };
        if let Some(parent) = self.meta_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_vec(&meta) {
            let _ = std::fs::write(&self.meta_path, json);
        }
    }
}

pub(crate) fn target_and_features_dir() -> String {
    let mut h = Sha256::new();
    h.update(env!("CARGO_PKG_VERSION").as_bytes());
    let flags: &[(&str, bool)] = &[
        ("cuda", cfg!(feature = "cuda")),
        ("experimental-wggo", cfg!(feature = "experimental-wggo")),
        ("experimental-wrga", cfg!(feature = "experimental-wrga")),
        ("experimental-cep", cfg!(feature = "experimental-cep")),
        ("experimental-cfie", cfg!(feature = "experimental-cfie")),
        ("experimental-csha", cfg!(feature = "experimental-csha")),
        ("experimental-cpdt", cfg!(feature = "experimental-cpdt")),
        ("experimental-cpkd", cfg!(feature = "experimental-cpkd")),
        ("experimental-fase", cfg!(feature = "experimental-fase")),
        ("interop-hub", cfg!(feature = "interop-hub")),
        ("interop-onnx", cfg!(feature = "interop-onnx")),
        ("tokenizer-onig", cfg!(feature = "tokenizer-onig")),
    ];
    for (name, on) in flags {
        h.update(name.as_bytes());
        h.update([u8::from(*on)]);
    }
    let digest: [u8; 32] = h.finalize().into();
    let short_feat = &hex32(&digest)[..12];
    format!("{}-{}-{}", std::env::consts::ARCH, std::env::consts::OS, short_feat)
}

pub(crate) fn cache_root(file: &Path) -> PathBuf {
    let base = match file.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    base.join(".nsl-cache")
        .join("v1")
        .join(target_and_features_dir())
}

pub(crate) fn source_key(file: &Path) -> String {
    let canon = std::fs::canonicalize(file).unwrap_or_else(|_| file.to_path_buf());
    let mut h = Sha256::new();
    h.update(canon.to_string_lossy().as_bytes());
    let digest: [u8; 32] = h.finalize().into();
    hex32(&digest)[..16].to_string()
}

pub(crate) fn check_cache_path(file: &Path) -> PathBuf {
    cache_root(file)
        .join("check")
        .join(format!("{}.json", source_key(file)))
}

pub(crate) fn load_check_record(file: &Path) -> Option<CachedCheckRecord> {
    let bytes = std::fs::read(check_cache_path(file)).ok()?;
    serde_json::from_slice(&bytes).ok()
}

pub(crate) fn save_check_record(file: &Path, record: &CachedCheckRecord) {
    let path = check_cache_path(file);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_vec(record) {
        let _ = std::fs::write(path, json);
    }
}

pub(crate) fn has_removed_defs(graph: &DefGraph, prev: &[CachedDefMeta]) -> bool {
    let cur_keys: HashSet<&DefKey> = graph.nodes.iter().map(|n| &n.key).collect();
    prev.iter().any(|p| !cur_keys.contains(&p.key))
}

fn sanitize_name(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn def_kind_tag(kind: DefKind) -> u8 {
    match kind {
        DefKind::Fn => 1,
        DefKind::Test => 2,
        DefKind::Model => 3,
        DefKind::Struct => 4,
        DefKind::Enum => 5,
        DefKind::Const => 6,
        DefKind::Kernel => 7,
        DefKind::Dataset => 8,
        DefKind::Datatype => 9,
        DefKind::Train => 10,
        DefKind::Distill => 11,
        DefKind::Serve => 12,
        DefKind::Import => 13,
        DefKind::TopStmt => 14,
    }
}

fn compute_harness_hash(
    graph: &DefGraph,
    split_fns: &[String],
    mode: &str,
    options_hex: &str,
) -> String {
    let split_set: HashSet<&str> = split_fns.iter().map(|s| s.as_str()).collect();
    let mut h = Sha256::new();
    h.update(b"harness_v1");
    h.update(mode.as_bytes());
    h.update([0]);
    h.update(options_hex.as_bytes());
    h.update([0]);
    h.update((split_fns.len() as u64).to_le_bytes());
    for name in split_fns {
        h.update(name.as_bytes());
        h.update([0]);
    }
    h.update((graph.nodes.len() as u64).to_le_bytes());
    for node in &graph.nodes {
        h.update([def_kind_tag(node.key.kind)]);
        h.update(node.key.name.as_bytes());
        h.update([0]);
        h.update((node.key.ordinal as u64).to_le_bytes());
        h.update([u8::from(node.is_test)]);
        h.update(node.sig_hash);
        let is_split_fn = matches!(node.key.kind, DefKind::Fn | DefKind::Test)
            && split_set.contains(node.key.name.as_str());
        if !is_split_fn {
            h.update(node.body_hash);
        }
    }
    let digest: [u8; 32] = h.finalize().into();
    hex32(&digest)
}

/// Build or reuse split per-definition `.o` files + companion harness `.o`
/// under `.nsl-cache/v1/`. Returns `Ok(None)` when the module is ineligible
/// for splitting (so callers fall back cleanly to whole-module compilation).
pub(crate) fn prepare_split_objects(
    file: &Path,
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    options: &CompileOptions,
    mode: HarnessMode,
    dump_ir: bool,
) -> Result<Option<SplitObjectsResult>, CodegenError> {
    if dump_ir {
        return Ok(None);
    }
    let eligible = eligible_def_fn_names(ast, interner, options);
    if eligible.is_empty() {
        return Ok(None);
    }

    let mode_str = match mode {
        HarnessMode::Build => "build",
        HarnessMode::Test => "test",
    };
    let graph = DefGraph::build(ast, interner);
    let options_fp = options_fingerprint(options, mode_str);
    let options_hex = hex32(&options_fp);
    let harness_hash = compute_harness_hash(&graph, &eligible, mode_str, &options_hex);

    let obj_root = cache_root(file)
        .join("obj")
        .join(format!("{}_{}", source_key(file), &options_hex[..16]));
    let defs_dir = obj_root.join("defs");
    let meta_path = obj_root.join("meta.json");
    if std::fs::create_dir_all(&defs_dir).is_err() {
        return Ok(None);
    }

    let prev_meta: Option<CachedBuildMeta> = std::fs::read(&meta_path)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok());

    let (dirty_tests, prev_passed_tests) = match &prev_meta {
        Some(prev) if !has_removed_defs(&graph, &prev.graph) => {
            let plan = graph.diff(&prev.graph);
            (
                plan.dirty_tests.into_iter().collect::<HashSet<String>>(),
                prev.passed_tests.iter().cloned().collect::<HashSet<String>>(),
            )
        }
        _ => {
            let all_tests: HashSet<String> = graph
                .nodes
                .iter()
                .filter(|n| n.is_test)
                .map(|n| n.key.name.clone())
                .collect();
            (all_tests, HashSet::new())
        }
    };

    // Map top-level function name -> body_hash hex for cache file naming.
    let mut body_hashes = std::collections::HashMap::new();
    for node in &graph.nodes {
        if matches!(node.key.kind, DefKind::Fn | DefKind::Test) {
            body_hashes.insert(node.key.name.clone(), hex32(&node.body_hash));
        }
    }

    let mut obj_paths = Vec::with_capacity(eligible.len() + 1);

    for fn_name in &eligible {
        let Some(body_hex) = body_hashes.get(fn_name) else {
            return Ok(None);
        };
        let sanitized = sanitize_name(fn_name);
        let obj_path = defs_dir.join(format!("{sanitized}_{body_hex}.o"));
        if !obj_path.exists() {
            // Remove older versions of this same definition so disk stays tidy.
            if let Ok(entries) = std::fs::read_dir(&defs_dir) {
                let prefix = format!("{sanitized}_");
                for entry in entries.flatten() {
                    let fname = entry.file_name();
                    let s = fname.to_string_lossy();
                    if s.starts_with(&prefix)
                        && s.ends_with(".o")
                        && s.len() == prefix.len() + 64 + 2
                    {
                        let _ = std::fs::remove_file(entry.path());
                    }
                }
            }
            let bytes = compile_def_fn_object(ast, interner, type_map, fn_name, options)?;
            std::fs::write(&obj_path, bytes).map_err(|e| {
                CodegenError::new(format!("failed to write cached obj '{}': {e}", obj_path.display()))
            })?;
        }
        obj_paths.push(obj_path);
    }

    let split_set: HashSet<String> = eligible.iter().cloned().collect();
    let harness_path = obj_root.join(format!("harness_{harness_hash}.o"));
    let (test_fns, rebuilt_harness) = if harness_path.exists()
        && prev_meta
            .as_ref()
            .is_some_and(|m| m.harness_hash == harness_hash && (mode == HarnessMode::Build || !m.test_fns.is_empty()))
    {
        let cached_tests = prev_meta
            .as_ref()
            .map(|m| m.test_fns.clone())
            .unwrap_or_default();
        (cached_tests, false)
    } else {
        // Clean superseded harness objects in this bucket.
        if let Ok(entries) = std::fs::read_dir(&obj_root) {
            for entry in entries.flatten() {
                let s = entry.file_name().to_string_lossy().into_owned();
                if s.starts_with("harness_") && s.ends_with(".o") {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
        let (bytes, test_fns) = compile_harness_object(
            ast,
            interner,
            type_map,
            &split_set,
            mode,
            dump_ir,
            options,
        )?;
        std::fs::write(&harness_path, bytes).map_err(|e| {
            CodegenError::new(format!(
                "failed to write cached harness obj '{}': {e}",
                harness_path.display()
            ))
        })?;
        (test_fns, true)
    };
    obj_paths.push(harness_path);

    // Ensure ordered deduplication isn't needed; eligible names are distinct.
    let _ = BTreeSet::<String>::new();

    Ok(Some(SplitObjectsResult {
        obj_paths,
        test_fns,
        dirty_tests,
        prev_passed_tests,
        rebuilt_harness,
        meta_path,
        graph_meta: graph.to_cached_meta(),
        split_fns: eligible,
        harness_hash,
    }))
}
