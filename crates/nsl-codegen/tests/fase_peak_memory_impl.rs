//! Implementation of the peak-memory regression test.
//!
//! What it compares: two NSL paths. Under `--source-ad` the accumulation
//! hook folds each parameter's gradient into its accumulator and frees it
//! before the next one is computed; under tape AD the whole gradient list
//! of a micro-batch is built first and then added. The test asserts that
//! the first peaks lower than the second.
//!
//! What it does not show: that accumulation with a fused optimizer step
//! uses less memory than ordinary in-place accumulation. A loop that does
//! `grad += g` per micro-batch also holds one accumulator per parameter and
//! one gradient at a time, which is what the hook path holds; there is no
//! saving against that baseline, and this test's baseline is NSL's own
//! tape path, which holds more than either.
//!
//! Uses `cargo run -p nsl-cli` to invoke `nsl build --shared-lib`, then
//! libloading to dlopen the produced library and call the exported symbols
//! directly in-process.
//!
//! This file is `#[path]`-included by `fase_peak_memory.rs` only when the
//! `test-hooks` feature is active.  When cargo discovers this file directly
//! (as an independent integration test crate), the `#![cfg]` below ensures
//! the test is skipped on non-test-hooks builds, keeping the default test run clean.
#![cfg(feature = "test-hooks")]

#[path = "../../nsl-cli/tests/support/nested_cargo.rs"]
mod nested_cargo;

use libloading::{Library, Symbol};
use std::path::{Path, PathBuf};

/// Workspace root: CARGO_MANIFEST_DIR/../../..
fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/fase_peak_memory.nsl")
}

/// Locate the nsl_runtime static lib that was built with `test-hooks` active.
///
/// The `find_feature_matched_runtime_lib` heuristic in `linker.rs` only
/// checks the CUDA feature, so when both test-hooks and non-test-hooks libs
/// coexist in `target/debug/build/` it might select the wrong one.
///
/// We scan the fingerprints ourselves, filter to only those that list
/// "test-hooks" in their features, and return the newest matching lib.
/// If none is found we return `None` and let the linker use its own heuristic.
fn find_test_hooks_runtime_lib() -> Option<PathBuf> {
    // This test binary lives under `<target>/<profile>/build/`, so the profile
    // dir is above that `build` directory. Deriving it from the
    // executable rather than walking up from CARGO_MANIFEST_DIR for a
    // literal `target/` keeps the lookup correct under CARGO_TARGET_DIR,
    // where the old walk found nothing and silently handed the linker its
    // own (feature-blind) heuristic.
    let exe = std::env::current_exe().ok()?;
    let build_dir = exe.ancestors().find(|dir| dir.ends_with("build"))?;
    find_test_hooks_lib_in(&build_dir.join("nsl-runtime"))
}

/// Return true iff the fingerprint JSON content has "test-hooks" in the
/// *active* features field (not in declared_features).
///
/// The fingerprint JSON format for the `features` field is:
///   `"features":"[\"default\", \"test-hooks\"]"`
/// We extract the substring after the first `"features":"` and before the
/// first closing `"` that ends the escaped array, then check for test-hooks.
fn active_features_include_test_hooks(json: &str) -> bool {
    // Find the "features": key (not "declared_features")
    let marker = "\"features\":\"";
    let Some(start) = json.find(marker) else {
        return false;
    };
    let after_key = &json[start + marker.len()..];
    // The value ends at the first unescaped `"` that closes the string.
    // Since the content is an escaped JSON array like `[\"default\"]`,
    // we find the `]"` sequence which marks the end of the value.
    let end = after_key.find("]\"").map(|i| i + 1).unwrap_or(after_key.len());
    let features_value = &after_key[..end];
    features_value.contains("test-hooks")
}

fn find_test_hooks_lib_in(units_dir: &Path) -> Option<PathBuf> {
    let ext = if cfg!(windows) { "lib" } else { "a" };
    let prefix = if cfg!(windows) {
        "nsl_runtime-"
    } else {
        "libnsl_runtime-"
    };

    let entries = std::fs::read_dir(units_dir).ok()?;
    let mut candidates: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();

    for entry in entries.flatten() {
        let hash = entry.file_name();
        let hash = hash.to_string_lossy();
        let fingerprint_path = entry.path().join("fingerprint").join("lib-nsl_runtime.json");
        let Ok(content) = std::fs::read_to_string(&fingerprint_path) else {
            continue;
        };

        // Only keep libs where "test-hooks" appears in the *active* features
        // (the "features" field, not "declared_features").
        // The JSON looks like: {"features":"[\"default\", \"test-hooks\"]",...}
        // We extract the value of the "features" key by finding the first
        // occurrence of `"features":"` and reading until the closing `"` that
        // follows the array literal.
        if !active_features_include_test_hooks(&content) {
            continue;
        }

        // Find the corresponding .lib / .a in the unit's outputs.
        let lib_name = format!("{}{}.{}", prefix, hash, ext);
        let lib_path = entry.path().join("out").join(&lib_name);
        if lib_path.exists() {
            let mtime = lib_path
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            candidates.push((mtime, lib_path));
        }
    }

    // Return the most recently modified test-hooks lib.
    candidates.into_iter().max_by_key(|(mtime, _)| *mtime).map(|(_, p)| p)
}

/// Invoke `cargo run -p nsl-cli -- build --shared-lib [--source-ad] <fixture> -o <out>`
/// and return the .dll/.so/.dylib path.
///
/// Uses `env!("CARGO")` + `--manifest-path` (same pattern as
/// `fase_numerical_validation.rs`) so the test works whether invoked via
/// `cargo test` or as a standalone binary, and the correct feature flags are
/// forwarded automatically.
///
/// If a test-hooks runtime lib can be located in this test binary's
/// `<profile>/build/`, it is passed via `NSL_RUNTIME_LIB_PATH_OVERRIDE` to
/// ensure the linker inside the spawned nsl-cli process picks the right
/// library.
fn build_fixture(fixture: &Path, source_ad: bool, out_dir: &Path) -> PathBuf {
    let root = workspace_root();
    let cargo_toml = root.join("Cargo.toml");
    let stdlib_path = root.join("stdlib");

    let ext = if cfg!(windows) {
        "dll"
    } else if cfg!(target_os = "macos") {
        "dylib"
    } else {
        "so"
    };
    let suffix = if source_ad { "source_ad" } else { "tape_ad" };
    let stem = fixture.file_stem().expect("fixture name").to_string_lossy();
    let lib_name = if cfg!(windows) {
        format!("{}_{}.{}", stem, suffix, ext)
    } else {
        format!("lib{}_{}.{}", stem, suffix, ext)
    };
    let out_path = out_dir.join(&lib_name);

    let mut cmd = nested_cargo::command();
    cmd.args(["run", "-q", "--manifest-path"])
        .arg(&cargo_toml)
        .args(["-p", "nsl-cli"])
        .arg("--features")
        // Feature-compatibility guard (see fase_numerical_validation.rs):
        // never replace target/debug/nsl with a non-CUDA binary mid-suite.
        .arg(if cfg!(feature = "cuda") {
            "test-hooks,cuda"
        } else {
            "test-hooks"
        })
        .arg("--")
        .arg("build")
        .arg("--shared-lib")
        .arg(fixture)
        .arg("-o")
        .arg(&out_path)
        .env("NSL_STDLIB_PATH", &stdlib_path);

    if source_ad {
        cmd.arg("--source-ad");
    }

    // Ensure the spawned nsl-cli uses the test-hooks runtime lib.
    // linker.rs's find_feature_matched_runtime_lib only checks the CUDA
    // feature, so it can select the wrong lib when both test-hooks and
    // non-test-hooks builds coexist.
    match find_test_hooks_runtime_lib() {
        Some(lib_path) => {
            eprintln!(
                "[fase_peak_memory] setting NSL_RUNTIME_LIB_PATH_OVERRIDE={}",
                lib_path.display()
            );
            cmd.env("NSL_RUNTIME_LIB_PATH_OVERRIDE", &lib_path);
        }
        None => eprintln!(
            "[fase_peak_memory] no test-hooks runtime lib found next to {}; \
             the linker's own (feature-blind) heuristic will pick the lib",
            std::env::current_exe()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| "<unknown exe>".into())
        ),
    }

    let output = cmd.output().expect("failed to spawn cargo run nsl-cli build");

    assert!(
        output.status.success(),
        "nsl build --shared-lib failed (source_ad={})\nstdout: {}\nstderr: {}",
        source_ad,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(
        out_path.exists(),
        "expected shared library at {:?} but was not produced",
        out_path
    );
    out_path
}

/// Load the shared library, reset the peak counter, run `main`, read the peak.
///
/// Each loaded library has its own copy of the peak-tracking state because the
/// test-hooks atomics live in the runtime which is statically linked into the
/// shared library.
fn run_and_measure_peak(dll_path: &Path) -> usize {
    unsafe {
        let lib = Library::new(dll_path)
            .unwrap_or_else(|e| panic!("load shared library {:?}: {}", dll_path, e));

        let reset: Symbol<unsafe extern "C" fn()> = lib
            .get(b"nsl_cpu_peak_reset\0")
            .expect("nsl_cpu_peak_reset symbol not exported");
        let peak: Symbol<unsafe extern "C" fn() -> i64> = lib
            .get(b"nsl_cpu_peak_bytes\0")
            .expect("nsl_cpu_peak_bytes symbol not exported");
        let main_fn: Symbol<unsafe extern "C" fn()> = lib
            .get(b"main\0")
            .expect("main symbol not exported");

        reset();
        main_fn();
        peak() as usize
    }
}

#[test]
fn source_ad_peak_is_lower_than_tape_ad() {
    let out_dir = tempfile::TempDir::new().expect("tempdir");

    let tape_dll = build_fixture(&fixture_path(), /*source_ad=*/ false, out_dir.path());
    let source_dll = build_fixture(&fixture_path(), /*source_ad=*/ true, out_dir.path());

    let peak_tape = run_and_measure_peak(&tape_dll);
    let peak_source = run_and_measure_peak(&source_dll);

    // The fixture has four 256x256 weight matrices, 256 KB of f32 gradient
    // each. The tape path holds all four at once (about 1 MB); the hook
    // holds one at a time. Expected difference: at least 400 KB, which
    // leaves room for bookkeeping noise. Measured: 4.21 MB against 3.42 MB.
    const MIN_DELTA_BYTES: usize = 400_000;

    println!("peak_tape   = {} bytes", peak_tape);
    println!("peak_source = {} bytes", peak_source);
    println!(
        "delta       = {} bytes",
        peak_tape.saturating_sub(peak_source)
    );

    assert!(
        peak_tape >= peak_source + MIN_DELTA_BYTES,
        "expected source-AD peak at least {} bytes below tape-AD; \
         got tape={} source={} (delta={})",
        MIN_DELTA_BYTES,
        peak_tape,
        peak_source,
        peak_tape.saturating_sub(peak_source),
    );
}

/// A step or callback that assigns a field frees the tensor it replaces, so
/// the peak does not depend on how many steps run. Each used to leave one
/// 256 KB tensor behind.
#[test]
fn assigned_fields_do_not_raise_the_peak_with_each_step() {
    let out_dir = tempfile::TempDir::new().expect("tempdir");
    let peak = |epochs: usize, source_ad: bool| {
        let program = out_dir.path().join(format!("assigned_{epochs}.nsl"));
        let source = format!(
            r#"model Net:
    w: Tensor = ones([256, 256]) * 0.001
    _average: Tensor = zeros([256, 256])

    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

let m = Net()
let x = ones([1, 256])

train(model = m, epochs = {epochs}, grad_accumulation = 2):
    optimizer: SGD(lr = 0.001)
    step(batch):
        let loss = mean(m.forward(x))
    callbacks:
        on_step(step, loss):
            m._average = m._average * 0.9 + m.w * 0.1
            m.w = clamp(m.w, -1.0, 1.0)
"#
        );
        std::fs::write(&program, source).expect("write the program");
        run_and_measure_peak(&build_fixture(&program, source_ad, out_dir.path()))
    };
    for source_ad in [false, true] {
        let (short, long) = (peak(4, source_ad), peak(24, source_ad));
        println!("source_ad = {source_ad}: {short} bytes after 4 steps, {long} after 24");
        assert!(
            long < short + 256 * 256 * 4,
            "source_ad = {source_ad}: the peak grew from {short} to {long} bytes over 20 more steps",
        );
    }
}

/// The peak of a source-AD loop is the same number of bytes however many steps
/// run. The scalar tensors made for constants, the 1.0 the backward starts
/// from among them, used to stay allocated: 4 bytes of data a step for each,
/// which the one above is too coarse to see.
#[test]
fn the_source_ad_peak_does_not_grow_by_a_byte() {
    let out_dir = tempfile::TempDir::new().expect("tempdir");
    let peak = |epochs: usize| {
        let program = out_dir.path().join(format!("constants_{epochs}.nsl"));
        let source = format!(
            r#"model Net:
    w: Tensor = ones([16, 16]) * 0.001

    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

let m = Net()
let x = ones([1, 16])

train(model = m, epochs = {epochs}, grad_accumulation = 2):
    optimizer: SGD(lr = 0.001)
    step(batch):
        let loss = mean(m.forward(x) * 2.0)
"#
        );
        std::fs::write(&program, source).expect("write the program");
        run_and_measure_peak(&build_fixture(&program, true, out_dir.path()))
    };
    assert_eq!(peak(4), peak(104), "peak bytes after 4 steps and after 104");
}
