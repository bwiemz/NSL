//! The checker gives no type to a parameter without one, or to what its methods
//! return. A value of unknown type was lowered as a tensor even where it was a
//! float, so arithmetic on `.item()` of such a parameter did not compile.

use std::path::Path;
use std::process::Command;

#[test]
fn a_float_of_unknown_type_is_a_number() {
    let program = r#"fn step(t) -> float:
    let a = t.sum().item()
    let b = t.mean().item()
    print(a + b)
    print(a - b)
    print(a * 2.0)
    print(2.0 * a)
    print(a / b)
    print(-a)
    if a > b:
        print(1)
    if a > 0.0:
        print(2)
    print(abs(-a))
    print(sqrt(b * 8.0))
    print(exp(a - a))
    print(log(b / b))
    print(sin(a - a))
    print(cos(a - a))
    print(int(a))
    print(float(a))
    print((a * t).sum().item())
    print((t * b).sum().item())
    print((-t).sum().item())
    let n = a
    for i in range(2):
        n = n + 1.0
    return n

print(step(full([4], 2.0)))
"#;
    let expected = "10 6 16 16 4 -8 1 2 8 4 1 0 0 1 8 8 64 16 -8 10";
    let flags: [&[&str]; 2] = [&[], &["--source-ad"]];
    for flags in flags {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("program.nsl"), program).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
            .arg("run")
            .args(flags)
            .arg(dir.path().join("program.nsl"))
            .current_dir(dir.path())
            .env("NSL_STDLIB_PATH", Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"))
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "{flags:?}: {:?}\n{stdout}\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        let lines: Vec<&str> = stdout.split_whitespace().collect();
        let wanted: Vec<&str> = expected.split_whitespace().collect();
        assert_eq!(lines, wanted, "{flags:?}");
    }
}
