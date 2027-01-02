//! `nsl build` must work where cargo/rustc are not on PATH: a shipped `nsl`
//! links with the system C compiler and must never reach for the Rust
//! toolchain.

use std::path::PathBuf;
use std::process::Command;

fn workspace_root() -> PathBuf {
    // CARGO_MANIFEST_DIR = <root>/crates/nsl-cli
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn nsl_build_succeeds_without_cargo_on_path() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("minimal_model.nsl");
    std::fs::copy(
        workspace_root().join("crates/nsl-cli/tests/fixtures/minimal_model.nsl"),
        &model,
    )
    .expect("copy fixture");

    // Strip cargo/rustup/toolchain entries from PATH.
    let orig_path = std::env::var("PATH").unwrap_or_default();
    let separator = if cfg!(windows) { ';' } else { ':' };
    let stripped_path: String = orig_path
        .split(separator)
        .filter(|entry| {
            let low = entry.to_ascii_lowercase();
            !low.contains(".cargo") && !low.contains("rustup") && !low.contains("toolchain")
        })
        .collect::<Vec<_>>()
        .join(&separator.to_string());
    assert!(
        !stripped_path.is_empty(),
        "PATH was nothing but toolchain entries; the linker needs a C compiler somewhere"
    );

    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .arg("build")
        .arg(&model)
        .env("PATH", &stripped_path)
        .env("NSL_STDLIB_PATH", workspace_root().join("stdlib"))
        .output()
        .expect("run nsl");
    assert_eq!(
        out.status.code(),
        Some(0),
        "build should succeed without cargo/rustc on PATH.\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    // `<stem>` beside the source, `<stem>.exe` on Windows.
    let binary = dir.path().join(format!("minimal_model{}", std::env::consts::EXE_SUFFIX));
    assert!(binary.is_file(), "no linked binary beside the source");
}
