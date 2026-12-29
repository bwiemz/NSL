//! A container keeps a computed tensor that the checker does not type as one:
//! `t * 2.0` of an unannotated `t`, `clamp` of an `Optional<Tensor>`. The
//! statement that computed it releases its temporaries, so the container takes
//! a reference of its own. Without one the program read reused memory, or
//! aborted on an invalid tensor handle.

use std::path::Path;
use std::process::Command;

/// Run `source` and return what it prints, one line each.
fn prints(source: &str) -> Vec<String> {
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("program.nsl");
    std::fs::write(&program, source).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .arg("run")
        .arg(&program)
        .current_dir(dir.path())
        .env(
            "NSL_STDLIB_PATH",
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"),
        )
        // Freed blocks are overwritten (glibc).
        .env("MALLOC_PERTURB_", "165")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{:?}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect()
}

fn four(v: i32) -> String {
    format!("tensor([{v}.0, {v}.0, {v}.0, {v}.0])")
}

/// The fields of a model with an unannotated parameter and an optional one.
#[test]
fn model_fields_keep_their_computed_elements() {
    let out = prints(
        r#"model M(t, o: Optional<Tensor>):
    listed: list<Tensor> = [t * 2.0, t + 2.0]
    mapped: dict<str, Tensor> = {"a": t * 4.0}
    paired: (Tensor, int) = (t * 5.0, 1)
    repeated: list<Tensor> = [t * 6.0 for i in range(2)]
    methods: list<Tensor> = [t.to(f64), t.sum()]
    negated: list<Tensor> = [neg(o) * 7.0, -t]
    clamped: dict<str, Tensor> = {"k": clamp(o, 0.0, 10.0) + 8.0}
    gathered: (Tensor, int) = (gather(o, 0, tensor([0.0])) * 10.0, 1)

let m = M(ones([4]), ones([4]))
let junk = [full([4], 99.0) for i in range(80)]
let more = [full([1], 99.0) for i in range(80)]
print(m.listed[0])
print(m.listed[1])
print(m.mapped["a"])
print(m.paired[0])
print(m.repeated[1])
print(m.methods[0])
print(m.methods[1])
print(m.negated[0])
print(m.negated[1])
print(m.clamped["k"])
print(m.gathered[0])
"#,
    );
    let mut expected = vec![four(2), four(3), four(4), four(5), four(6), four(1)];
    expected.push("4.0".into());
    expected.extend([four(-7), four(-1), four(9)]);
    expected.push("10.0".into());
    assert_eq!(out, expected);
}

/// Every other way a statement puts such a tensor where it is kept: a literal,
/// a comprehension, `append`, a constructor, a function that returns its
/// argument in a list, a `return`, a destructuring and a `match` binding.
#[test]
fn statements_keep_the_computed_tensors_they_store() {
    let out = prints(
        r#"struct S:
    w: Tensor

model Kept(w: Tensor):
    w: Tensor = w

fn wrap(p) -> list<Tensor>:
    return [p]

fn returned(t) -> list<Tensor>:
    return [t * 2.0]

fn returned_pair(t) -> (Tensor, int):
    return (t * 3.0, 1)

fn f(t) -> int:
    let listed: list<Tensor> = [t * 4.0]
    let repeated: list<Tensor> = [t * 5.0 for i in range(2)]
    let nested = [[t * 6.0] for i in range(2)]
    let keyed = [{"a": t * 7.0} for i in range(2)]
    let grown: list<Tensor> = []
    for i in range(2):
        grown.append(t * 8.0)
    let boxed = S(t * 9.0)
    let built = Kept(t * 10.0)
    let wrapped = wrap(t * 11.0)
    let back = returned(t)
    let pair = returned_pair(t)
    let (a, b) = (t * 12.0, t * 13.0)
    let matched: list<Tensor> = []
    match t * 14.0:
        case v:
            matched.append(v)
    let stored: list<Tensor> = [ones([4])]
    stored[0] = t * 15.0
    let junk = [full([4], 99.0) for i in range(80)]
    print(listed[0])
    print(repeated[1])
    print(nested[1][0].sum())
    print(keyed[1]["a"].sum())
    print(grown[0])
    print(grown[1])
    print(boxed.w)
    print(built.w)
    print(wrapped[0])
    print(back[0])
    print(pair[0])
    print(a.sum())
    print(b.sum())
    print(matched[0])
    print(stored[0])
    return 0

let n = f(ones([4]))
"#,
    );
    let mut expected = vec![four(4), four(5), "24.0".into(), "28.0".into()];
    expected.extend([8, 8, 9, 10, 11, 2, 3].map(four));
    expected.extend(["48.0".into(), "52.0".into(), four(14), four(15)]);
    assert_eq!(out, expected);
}
