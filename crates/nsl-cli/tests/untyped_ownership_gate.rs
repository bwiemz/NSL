//! Ownership of values whose type the checker does not know: what untyped
//! lambdas, untyped functions and untyped `if` expressions hand back, and
//! what an imported module reads out of a field.

use std::process::Command;

fn run_program(files: &[(&str, &str)], tag: &str) -> std::process::Output {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let tmp = std::env::temp_dir().join(format!("nsl_untyped_own_{}_{tag}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    for (name, source) in files {
        std::fs::write(tmp.join(name), source).unwrap();
    }
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["run", "--deterministic"])
        .arg(tmp.join(files[0].0))
        .current_dir(&tmp)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .env("MALLOC_PERTURB_", "165")
        .output()
        .expect("spawn nsl run");
    std::fs::remove_dir_all(&tmp).ok();
    out
}

/// The lines the program prints.
fn assert_prints(files: &[(&str, &str)], tag: &str, expected: &[&str]) {
    let out = run_program(files, tag);
    assert!(
        out.status.success(),
        "[{tag}] run failed ({:?}):\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines, expected, "[{tag}]");
}

fn assert_main_prints(source: &str, tag: &str, expected: &[&str]) {
    assert_prints(&[("main.nsl", source)], tag, expected);
}

/// The guarded release of a local of unknown type used to read memory at
/// whatever integer the local held.
#[cfg(unix)]
#[test]
fn a_large_integer_of_unknown_type_is_not_read_as_a_tensor() {
    let source = r#"
fn show() -> int:
    let g = |v| v
    let l = [100000000, "x"]
    let z = g(l[0])
    print(z)
    let d = {"a": 200000000, "b": "x"}
    let w = d["a"]
    print(w)
    for i in range(3):
        let each = d["a"]
        print(each)
    return 0

show()
"#;
    assert_main_prints(
        source,
        "integer",
        &["100000000", "200000000", "200000000", "200000000", "200000000"],
    );
}
