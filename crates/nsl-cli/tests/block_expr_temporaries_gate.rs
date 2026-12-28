//! A statement inside a block expression frees what it made itself, not what
//! the statement around it is still using.

use std::path::Path;
use std::process::Command;

#[test]
fn a_statement_in_an_if_arm_leaves_the_outer_operand_alone() {
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("program.nsl");
    // `x * 2.0` is waiting for the other side of `+` while `print` runs.
    std::fs::write(
        &program,
        r#"fn main():
    let x = ones([2]) * 3.0
    let y = (x * 2.0) + if true:
        print(1)
        x * 1.0
    else:
        x * 1.0
    print(y)

main()
"#,
    )
    .unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .arg("run")
        .arg(&program)
        .current_dir(dir.path())
        .env("NSL_STDLIB_PATH", Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"))
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8_lossy(&out.stdout), "1\ntensor([9.0, 9.0])\n");
}
