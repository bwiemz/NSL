//! A test that spawns cargo goes through `support/nested_cargo.rs`.
//!
//! A nested cargo that inherits the package variables `cargo test` sets
//! (`CARGO_PKG_NAME`, `CARGO_MANIFEST_DIR`, ...) re-runs every build script
//! that declares `rerun-if-env-changed` on them (ring, libc, anyhow,
//! thiserror, proc-macro2) and rebuilds the workspace above them; the next
//! plain cargo rebuilds it again. The helper removes them. This gate keeps a
//! new test from spawning cargo around it.

#[path = "../support/nested_cargo.rs"]
mod nested_cargo;

use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/nsl-cli sits two levels below the repository root")
        .to_path_buf()
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn every_cargo_spawn_goes_through_the_helper() {
    let root = repo_root();
    let helper = root.join("crates/nsl-cli/tests/support/nested_cargo.rs");
    let mut files = Vec::new();
    for entry in std::fs::read_dir(root.join("crates")).unwrap().flatten() {
        rust_files(&entry.path(), &mut files);
    }
    assert!(files.len() > 500, "found only {} Rust files", files.len());
    // The cargo binary by any route: `env!("CARGO")` (exactly, not
    // `CARGO_MANIFEST_DIR`) catches a spawn rustfmt wrapped over lines or one
    // that goes through a variable. Spelled in pieces so this file does not
    // match itself.
    let spawns = [
        concat!("env!(", "\"CARGO\")"),
        concat!("Command::new(", "\"cargo\")"),
    ];
    let mut offenders = Vec::new();
    for file in &files {
        if *file == helper {
            continue;
        }
        let text = std::fs::read_to_string(file).unwrap_or_default();
        for (i, line) in text.lines().enumerate() {
            let code = !line.trim_start().starts_with("//");
            if code && spawns.iter().any(|s| line.contains(s)) {
                offenders.push(format!(
                    "{}:{}",
                    file.strip_prefix(&root).unwrap().display(),
                    i + 1
                ));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "these reach the cargo binary outside the helper, so a spawn would \
         carry the test's own package variables; use \
         `nested_cargo::command()` (#[path = \"support/nested_cargo.rs\"] mod \
         nested_cargo;) instead:\n{}",
        offenders.join("\n")
    );
}

#[test]
fn the_helper_removes_the_package_variables_and_keeps_the_rest() {
    for name in [
        "CARGO_PKG_NAME",
        "CARGO_PKG_VERSION_MAJOR",
        "CARGO_PKG_VERSION_PRE",
        "CARGO_MANIFEST_DIR",
        "CARGO_MANIFEST_PATH",
        "CARGO_CRATE_NAME",
        "CARGO_BIN_EXE_nsl",
        "OUT_DIR",
    ] {
        assert!(
            nested_cargo::describes_the_package_under_test(name),
            "{name}"
        );
    }
    // Cargo's own configuration and the toolchain must pass through.
    for name in [
        "CARGO",
        "CARGO_HOME",
        "CARGO_TARGET_DIR",
        "CARGO_PROFILE_DEV_DEBUG",
        "CARGO_BUILD_JOBS",
        "RUSTFLAGS",
        "RUSTUP_TOOLCHAIN",
        "NSL_STDLIB_PATH",
    ] {
        assert!(
            !nested_cargo::describes_the_package_under_test(name),
            "{name}"
        );
    }
    // `cargo test` really sets them on this process, so the helper has work to do.
    assert!(std::env::var_os("CARGO_PKG_NAME").is_some());
    let cmd = nested_cargo::command();
    let removed: Vec<String> = cmd
        .get_envs()
        .filter(|(_, v)| v.is_none())
        .map(|(k, _)| k.to_string_lossy().into_owned())
        .collect();
    assert!(removed.iter().any(|k| k == "CARGO_PKG_NAME"), "{removed:?}");
    assert!(
        removed.iter().any(|k| k == "CARGO_MANIFEST_DIR"),
        "{removed:?}"
    );
    assert!(!removed.iter().any(|k| k == "CARGO_HOME"), "{removed:?}");
}
