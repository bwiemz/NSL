//! Step 1C integration gate: content-hashed per-definition incremental
//! compilation for `nsl check`, `nsl build`, and `nsl test` (`--all`).

use assert_cmd::prelude::*;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime};
use tempfile::TempDir;

fn collect_obj_mtimes(root: &Path) -> BTreeMap<PathBuf, SystemTime> {
    let mut out = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().and_then(|e| e.to_str()) == Some("o")
                && let Ok(meta) = entry.metadata()
                && let Ok(mtime) = meta.modified()
            {
                out.insert(p, mtime);
            }
        }
    }
    out
}

#[test]
fn incremental_check_whitespace_and_body_edit() {
    let tmp = TempDir::new().unwrap();
    let src_path = tmp.path().join("prog.nsl");
    let src_a = r#"
fn helper(x: int) -> int:
    return x + 1

fn caller(x: int) -> int:
    return helper(x) * 2
"#;
    fs::write(&src_path, src_a).unwrap();

    // Cold check
    Command::cargo_bin("nsl")
        .unwrap()
        .args(["check"])
        .arg(&src_path)
        .assert()
        .success();

    assert!(tmp.path().join(".nsl-cache").join("v1").exists());

    // Whitespace / comment edit: zero invalidation, fast hit.
    let src_ws = r#"
# Top comment added
fn helper(x: int) -> int:
    # Inner comment added
    return x + 1


fn caller(x: int) -> int:
    return helper(x) * 2
"#;
    fs::write(&src_path, src_ws).unwrap();
    let t0 = Instant::now();
    Command::cargo_bin("nsl")
        .unwrap()
        .args(["check"])
        .arg(&src_path)
        .assert()
        .success();
    let ws_ms = t0.elapsed().as_millis();
    assert!(ws_ms < 500, "whitespace incremental check took {ws_ms}ms");

    // 1-line body edit: selective re-check succeeds fast.
    let src_body = src_ws.replace("return x + 1", "return x + 42");
    fs::write(&src_path, src_body).unwrap();
    let t1 = Instant::now();
    Command::cargo_bin("nsl")
        .unwrap()
        .args(["check"])
        .arg(&src_path)
        .assert()
        .success();
    let body_ms = t1.elapsed().as_millis();
    assert!(body_ms < 500, "1-line body incremental check took {body_ms}ms");

    // Introducing a type error in helper's body is still caught.
    let src_err = src_ws.replace("return x + 1", "return \"wrong_type\"");
    fs::write(&src_path, src_err).unwrap();
    Command::cargo_bin("nsl")
        .unwrap()
        .args(["check"])
        .arg(&src_path)
        .assert()
        .failure();
}

#[test]
fn incremental_build_reuses_unchanged_def_objects_and_harness() {
    let tmp = TempDir::new().unwrap();
    let src_path = tmp.path().join("app.nsl");
    let exe_path = tmp.path().join("app_bin");
    let src_a = r#"
fn helper_a(x: int) -> int:
    return x + 1

fn helper_b(x: int) -> int:
    return x * 10

fn caller(x: int) -> int:
    return helper_a(x) + helper_b(x)

fn main():
    let r = caller(3)
    print(r)
"#;
    fs::write(&src_path, src_a).unwrap();

    Command::cargo_bin("nsl")
        .unwrap()
        .args(["build"])
        .arg(&src_path)
        .arg("-o")
        .arg(&exe_path)
        .assert()
        .success();

    let out1 = Command::new(&exe_path).output().unwrap();
    assert!(out1.status.success());
    assert_eq!(String::from_utf8_lossy(&out1.stdout).trim(), "34");

    let cache_v1 = tmp.path().join(".nsl-cache").join("v1");
    let mtimes_1 = collect_obj_mtimes(&cache_v1);
    assert!(
        mtimes_1.keys().any(|p| p.file_name().unwrap().to_string_lossy().starts_with("helper_a_")),
        "expected cached helper_a obj: {mtimes_1:?}"
    );
    assert!(
        mtimes_1.keys().any(|p| p.file_name().unwrap().to_string_lossy().starts_with("harness_")),
        "expected cached harness obj: {mtimes_1:?}"
    );

    // Pause slightly so mtime differences would be observable on coarse filesystems.
    std::thread::sleep(std::time::Duration::from_millis(30));

    // 1-line body edit in helper_a ONLY.
    let src_b = src_a.replace("return x + 1", "return x + 100");
    fs::write(&src_path, src_b).unwrap();

    let t0 = Instant::now();
    Command::cargo_bin("nsl")
        .unwrap()
        .args(["build"])
        .arg(&src_path)
        .arg("-o")
        .arg(&exe_path)
        .assert()
        .success();
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_secs_f64() < 1.0,
        "incremental build took {:.3}s (expected < 1.0s)",
        elapsed.as_secs_f64()
    );

    let mtimes_2 = collect_obj_mtimes(&cache_v1);
    // helper_b, caller, and harness MUST stay at identical paths and mtimes.
    for prefix in ["helper_b_", "caller_", "harness_"] {
        let (p1, t1) = mtimes_1
            .iter()
            .find(|(p, _)| p.file_name().unwrap().to_string_lossy().starts_with(prefix))
            .expect("entry in mtimes_1");
        let (p2, t2) = mtimes_2
            .iter()
            .find(|(p, _)| p.file_name().unwrap().to_string_lossy().starts_with(prefix))
            .expect("entry in mtimes_2");
        assert_eq!(p1, p2, "{prefix} hash/path should be unchanged");
        assert_eq!(t1, t2, "{prefix} should NOT have been recompiled");
    }
    // helper_a MUST have a new body hash.
    let p1_a = mtimes_1
        .keys()
        .find(|p| p.file_name().unwrap().to_string_lossy().starts_with("helper_a_"))
        .unwrap();
    let p2_a = mtimes_2
        .keys()
        .find(|p| p.file_name().unwrap().to_string_lossy().starts_with("helper_a_"))
        .unwrap();
    assert_ne!(p1_a, p2_a, "helper_a should have a new object hash");

    let out2 = Command::new(&exe_path).output().unwrap();
    assert!(out2.status.success());
    assert_eq!(String::from_utf8_lossy(&out2.stdout).trim(), "133");
}

#[test]
fn incremental_test_skips_unaffected_and_all_reruns_everything() {
    let tmp = TempDir::new().unwrap();
    let src_path = tmp.path().join("suite.nsl");
    let src_a = r#"
fn helper_a(x: int) -> int:
    return x + 1

fn helper_b(x: int) -> int:
    return x + 2

fn caller_a(x: int) -> int:
    return helper_a(x)

@test
fn test_a():
    let v = caller_a(5)
    if v < 0:
        exit(1)

@test
fn test_b():
    let v = helper_b(5)
    if v != 7:
        exit(1)
"#;
    fs::write(&src_path, src_a).unwrap();

    // Cold run: both tests execute normally.
    let run1 = Command::cargo_bin("nsl")
        .unwrap()
        .args(["test"])
        .arg(&src_path)
        .output()
        .unwrap();
    assert!(run1.status.success(), "run1 failed: {}", String::from_utf8_lossy(&run1.stderr));
    let out1 = String::from_utf8_lossy(&run1.stdout);
    assert!(out1.contains("test_a ... PASS\n") || out1.contains("test_a ... PASS\r\n"));
    assert!(out1.contains("test_b ... PASS\n") || out1.contains("test_b ... PASS\r\n"));
    assert!(!out1.contains("PASS (cached)"));

    // 1-line body edit in helper_a: only test_a runs; test_b is skipped as cached!
    let src_b = src_a.replace("return x + 1", "return x + 10");
    fs::write(&src_path, src_b).unwrap();

    let t0 = Instant::now();
    let run2 = Command::cargo_bin("nsl")
        .unwrap()
        .args(["test"])
        .arg(&src_path)
        .output()
        .unwrap();
    let elapsed = t0.elapsed();
    assert!(run2.status.success(), "run2 failed: {}", String::from_utf8_lossy(&run2.stderr));
    assert!(
        elapsed.as_secs_f64() < 1.0,
        "incremental nsl test took {:.3}s (expected < 1.0s)",
        elapsed.as_secs_f64()
    );
    let out2 = String::from_utf8_lossy(&run2.stdout);
    assert!(!out2.contains("test_a ... PASS (cached)"), "dirty test_a should run: {out2}");
    assert!(out2.contains("test_a ... PASS"), "test_a should pass: {out2}");
    assert!(out2.contains("test_b ... PASS (cached)"), "clean test_b should be cached: {out2}");

    // `--all` bypasses test skipping and runs all matching tests.
    let run3 = Command::cargo_bin("nsl")
        .unwrap()
        .args(["test"])
        .arg(&src_path)
        .arg("--all")
        .output()
        .unwrap();
    assert!(run3.status.success());
    let out3 = String::from_utf8_lossy(&run3.stdout);
    assert!(!out3.contains("PASS (cached)"), "--all must run every test: {out3}");
    assert!(out3.contains("test_a ... PASS"));
    assert!(out3.contains("test_b ... PASS"));
}

#[test]
fn incremental_signature_edit_invalidates_callers() {
    let tmp = TempDir::new().unwrap();
    let src_path = tmp.path().join("sig.nsl");
    let src_a = r#"
fn helper_a(x: int) -> int:
    return x + 1

fn helper_b(x: int) -> int:
    return x + 2

fn caller_a(x: int) -> int:
    return helper_a(x)

@test
fn test_a():
    let v = caller_a(5)
    if v != 6:
        exit(1)

@test
fn test_b():
    let v = helper_b(5)
    if v != 7:
        exit(1)
"#;
    fs::write(&src_path, src_a).unwrap();

    Command::cargo_bin("nsl")
        .unwrap()
        .args(["check"])
        .arg(&src_path)
        .assert()
        .success();

    Command::cargo_bin("nsl")
        .unwrap()
        .args(["test"])
        .arg(&src_path)
        .assert()
        .success();

    // Signature change on helper_a breaks caller_a (which wasn't edited directly).
    let src_broken_sig = src_a.replace(
        "fn helper_a(x: int) -> int:\n    return x + 1",
        "fn helper_a(x: float) -> float:\n    return x + 1.0",
    );
    fs::write(&src_path, src_broken_sig).unwrap();
    Command::cargo_bin("nsl")
        .unwrap()
        .args(["check"])
        .arg(&src_path)
        .assert()
        .failure();
}
