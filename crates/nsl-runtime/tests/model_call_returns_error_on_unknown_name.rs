#![cfg(feature = "interop")]
//! nsl_model_call returns -1 and sets a thread-local error naming the
//! missing export plus listing available names when the requested
//! function isn't in the registry.

use std::ffi::{CStr, CString};

fn build_lib_with_one_export() -> (std::path::PathBuf, std::path::PathBuf) {
    use std::process::Command;
    let nsl = r#"
@export
fn alpha(x: Tensor<[4], f32>) -> Tensor<[4], f32>:
    return x
"#;
    let tmp = std::env::temp_dir().join(format!("nsl_unkn_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let src = tmp.join("m.nsl");
    std::fs::write(&src, nsl).unwrap();
    let weights = tmp.join("w.safetensors");
    std::fs::write(&weights, b"\x02\x00\x00\x00\x00\x00\x00\x00{}").unwrap();
    let lib_ext = if cfg!(target_os = "windows") {
        "dll"
    } else if cfg!(target_os = "macos") {
        "dylib"
    } else {
        "so"
    };
    let lib = tmp.join(format!("libm.{lib_ext}"));
    let manifest_dir: std::path::PathBuf = env!("CARGO_MANIFEST_DIR").into();
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let stdlib = workspace_root.join("stdlib");
    let status = Command::new(nsl_bin())
        .env("NSL_STDLIB_PATH", &stdlib)
        .args([
            "build",
            "--shared-lib",
            src.to_str().unwrap(),
            "-o",
            lib.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success(), "nsl build --shared-lib failed");
    (lib, weights)
}

/// Remove this test's compile-scratch directory.
///
/// These tests `nsl build --shared-lib` into their own temp dir and dlopen the
/// result; nothing ever removed it. Each such directory is ~138 MB (the shared
/// library statically links the runtime), and they accumulate one per suite
/// run. On a machine where /tmp is tmpfs that eventually exhausts it and the
/// LINKER starts failing with "No space left on device" — which surfaces as
/// unrelated-looking test failures across the workspace.
///
/// Honours NSL_KEEP_TEMP=1 for debugging, matching the CLI helper.
fn cleanup_scratch(tmp: &std::path::Path) {
    if std::env::var("NSL_KEEP_TEMP").as_deref() == Ok("1") {
        return;
    }
    let _ = std::fs::remove_dir_all(tmp);
}

#[test]
fn unknown_name_returns_minus_one_and_sets_export_missing_error() {
    let (lib, weights) = build_lib_with_one_export();
    let w = CString::new(weights.to_str().unwrap()).unwrap();
    let l = CString::new(lib.to_str().unwrap()).unwrap();
    let model = nsl_runtime::c_api::nsl_model_create_with_lib(
        w.as_ptr() as i64,
        l.as_ptr() as i64,
    );
    assert_ne!(model, 0);

    let unknown = CString::new("does_not_exist").unwrap();
    let rc = nsl_runtime::c_api::nsl_model_call(model, unknown.as_ptr() as i64, 0, 0, 0, 0);
    assert_eq!(rc, -1, "expected -1 for unknown export name");
    let err_ptr = nsl_runtime::c_api::nsl_get_last_error() as *const std::os::raw::c_char;
    let err = unsafe { CStr::from_ptr(err_ptr) }.to_string_lossy();
    assert!(
        err.contains("does_not_exist"),
        "error should name the missing export, got: {err}"
    );
    assert!(
        err.contains("alpha"),
        "error should list available exports, got: {err}"
    );

    nsl_runtime::c_api::nsl_model_destroy(model);

    cleanup_scratch(&std::env::temp_dir().join(format!("nsl_unkn_{}", std::process::id())));
}
/// Path to the `nsl` binary built by `cargo test --workspace`.
///
/// `nsl` lives in the sibling `nsl-cli` crate, so Cargo does not set
/// `CARGO_BIN_EXE_nsl` for this crate's integration tests, and assert_cmd 2.2+
/// no longer falls back to the target directory. Resolve it next to the running
/// test executable instead: `target/<profile>/build/.../<test>` -> `target/<profile>/nsl`.
fn nsl_bin() -> std::path::PathBuf {
    let mut dir = std::env::current_exe().expect("locate test executable");
    // `<profile>/build/<package>/<hash>/out/<test>`: up to `<profile>`.
    while !dir.ends_with("build") {
        assert!(dir.pop(), "test executable is not under a `build` directory");
    }
    dir.pop();
    dir.join(format!("nsl{}", std::env::consts::EXE_SUFFIX))
}
