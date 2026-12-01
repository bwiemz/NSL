//! `cargo` for a test that runs a nested build (`cargo run -p nsl-cli ...`).
//!
//! `cargo test` gives every test process the identity of the package under
//! test: `CARGO_PKG_NAME`, `CARGO_MANIFEST_DIR`, `CARGO_PKG_VERSION_*` and,
//! for a crate with a build script, `OUT_DIR`. A nested cargo that inherits
//! them compares them with the values recorded by the build that last ran
//! each build script, and ring, libc, anyhow, thiserror and proc-macro2
//! declare `rerun-if-env-changed` on them. So the nested cargo re-runs those
//! build scripts and rebuilds everything above them (ring -> rustls -> ureq
//! -> hf_hub -> nsl-runtime -> nsl-codegen -> nsl-cli), and the next plain
//! `cargo` (without the variables) rebuilds it all again. On the GPU
//! certification lane that was most of every job's wall time.
//!
//! [`command`] removes those variables, so a nested build sees the
//! environment a top-level `cargo` sees. Cargo sets them itself for every
//! compiler, build script and program it runs, so nothing the nested build
//! produces or runs loses them.
//!
//! Included by `#[path]` from each test that spawns cargo (nsl-codegen's
//! tests reach it as `../../nsl-cli/tests/support/nested_cargo.rs`).

// A test file may call `command` only under a feature its own build lacks.
#![allow(dead_code)]

use std::process::Command;

/// Whether `cargo test` sets `name` to describe the package under test.
pub fn describes_the_package_under_test(name: &str) -> bool {
    name.starts_with("CARGO_PKG_")
        || name.starts_with("CARGO_MANIFEST_")
        || name.starts_with("CARGO_BIN_EXE_")
        || matches!(
            name,
            "CARGO_CRATE_NAME" | "CARGO_PRIMARY_PACKAGE" | "CARGO_TARGET_TMPDIR" | "OUT_DIR"
        )
}

/// `Command::new(env!("CARGO"))` without the inherited package variables.
pub fn command() -> Command {
    let mut cmd = Command::new(env!("CARGO"));
    for (key, _) in std::env::vars_os() {
        if key.to_str().is_some_and(describes_the_package_under_test) {
            cmd.env_remove(&key);
        }
    }
    cmd
}
