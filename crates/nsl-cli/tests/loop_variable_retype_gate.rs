//! A `for` or `while let` leaves what it bound in the function's variable of
//! that name, while the checker went on typing it as before. A later read
//! printed a pointer, failed the Cranelift verifier, or stopped with `invalid
//! tensor handle`. Such a read is now a compile error. A `let` that unpacks
//! into an outer name of another type is refused like any other `let`.

use std::process::{Command, Output};

fn nsl(src: &str, args: &[&str]) -> Output {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = tempfile::tempdir().unwrap();
    let prog = dir.path().join("case.nsl");
    std::fs::write(&prog, src).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .arg(&prog)
        .current_dir(dir.path())
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl")
}

#[test]
fn a_name_a_loop_gave_another_type_cannot_be_used_after_it() {
    let mut wrong = Vec::new();
    for (name, src) in [
        ("tensor rows over int", "let r = 100\nfor r in ones([2, 2]):\n    pass\nprint(r)\n"),
        ("ints over tensor", "let t = zeros([2])\nfor t in [3, 4]:\n    pass\nprint(t)\n"),
        ("strs over int", "let k = 7\nfor k in [\"a\"]:\n    pass\nprint(k + 1)\n"),
        ("floats over int", "let r = 100\nfor r in [1.5]:\n    pass\nprint(r + 1)\n"),
        ("range over float", "let r = 2.5\nfor r in range(3):\n    pass\nprint(r + 1.0)\n"),
        ("tuple pattern", "let r = 100\nfor (r, s) in [(\"a\", 1)]:\n    pass\nprint(r + 1)\n"),
        ("parameter", "fn f(k: int) -> int:\n    for k in [\"a\"]:\n        pass\n    return k + 1\nprint(f(3))\n"),
        ("assigned after", "let k = 7\nfor k in [\"a\"]:\n    pass\nk = 8\nprint(k)\n"),
        ("read after an if", "let k = 7\nif true:\n    for k in [\"a\"]:\n        pass\nprint(k)\n"),
        ("untyped iterable", "fn f(xs):\n    let k = 7\n    for k in xs:\n        pass\n    print(k + 1)\nf(ones([2, 2]))\n"),
        ("while let", "let k = \"x\"\nlet n = 3\nwhile let k = n:\n    n -= 1\nprint(k)\n"),
    ] {
        let out = nsl(src, &["run"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        if out.status.code() != Some(1) || !stderr.contains("cannot be used here") {
            wrong.push(format!("{name}: {:?} {}{stderr}", out.status.code(), String::from_utf8_lossy(&out.stdout)));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The next turn of the outer loop would read the value the inner one left.
#[test]
fn inside_a_loop_the_reuse_itself_is_refused() {
    let src = "let k = 7\nfor i in range(2):\n    print(k)\n    for k in [\"a\"]:\n        pass\n";
    let out = nsl(src, &["run"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("cannot become str in it: an enclosing loop could use it again"), "{stderr}");
}

#[test]
fn an_unpacking_let_keeps_an_outer_names_type() {
    let src = "let r = 100\nif true:\n    let (r, s) = (\"a\", 1)\nprint(r + 1)\n";
    let out = nsl(src, &["run"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{}{stderr}", String::from_utf8_lossy(&out.stdout));
    assert!(stderr.contains("`r` is int outside this block and cannot become str in it"), "{stderr}");
}

/// Reusing a name is harmless when nothing reads it afterwards, when the type
/// is the same (the name then holds the last element, as in Python), and
/// after it is declared again.
#[test]
fn reuse_that_reads_nothing_stale_still_runs() {
    let src = "\
let s = \"label\"
print(s)
let squares = [1, 4]
for s in squares:
    print(s)
let k = 7
for k in range(3):
    pass
print(k)
let r = 100
for r in ones([2, 2]):
    pass
let r = 5
print(r)
fn f(r: int) -> int:
    return r
let q = 1
for q in [\"a\"]:
    print(q)
print(f(2))
";
    let out = nsl(src, &["run"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n"),
        "label\n1\n4\n2\n5\na\n2\n"
    );
}

/// A `step`, `eval` or callback body runs again, so a loop in one is like a
/// loop inside a loop: the next run would read what the loop left in a name
/// declared outside the body. A tensor's row printed as the int `k` on the
/// second step.
#[test]
fn a_train_body_cannot_retype_a_name_it_will_read_again() {
    let head = "\
model Linear:
    w: Tensor = ones([2, 1])

    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

let m = Linear()
let k = 7
train(model = m, epochs = 2):
    optimizer: AdamW(lr = 0.001)
    step(batch):
";
    let tail = "        let loss = sum(m.forward(ones([4, 2])))\n";
    let mut wrong = Vec::new();
    for (name, body) in [
        ("tensor rows", "        print(k)\n        for k in ones([2, 2]):\n            pass\n"),
        ("strs", "        print(k + 1)\n        for k in [\"a\"]:\n            pass\n"),
        ("in an if", "        if true:\n            print(k + 1)\n            for k in [\"a\"]:\n                pass\n"),
        ("while let", "        print(k + 1)\n        while let k = \"a\":\n            break\n"),
        // The body's `let` writes the same variable as the outer `k`.
        ("its own let too", "        let k = 5\n        for k in ones([2, 2]):\n            pass\n"),
        ("its own let in an if", "        if true:\n            let k = 5\n            for k in [\"a\"]:\n                pass\n"),
    ] {
        let out = nsl(&format!("{head}{body}{tail}"), &["check"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        if out.status.code() != Some(1) || !stderr.contains("the body around the loop runs again") {
            wrong.push(format!("{name}: {:?} {stderr}", out.status.code()));
        }
    }
    for (name, sections) in [
        ("eval", "        let loss = sum(m.forward(ones([4, 2])))\n    eval(batch):\n        print(k + 1)\n        for k in [\"a\"]:\n            pass\n"),
        ("callback", "        let loss = sum(m.forward(ones([4, 2])))\n    callbacks:\n        on_step(step, loss):\n            print(k + 1)\n            for k in [\"a\"]:\n                pass\n"),
    ] {
        let out = nsl(&format!("{head}{sections}"), &["check"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        if out.status.code() != Some(1) || !stderr.contains("the body around the loop runs again") {
            wrong.push(format!("{name}: {:?} {stderr}", out.status.code()));
        }
    }
    // A name of the same type, or one the body declares for itself, is fine.
    for (name, body) in [
        ("same type", "        print(k + 1)\n        for k in range(3):\n            pass\n"),
        ("the body's own", "        let n = 1\n        print(n + 1)\n        for n in [\"a\"]:\n            pass\n"),
        ("first bound by the loop", "        for n in [\"a\"]:\n            print(n)\n"),
    ] {
        let out = nsl(&format!("{head}{body}{tail}"), &["check"]);
        if out.status.code() != Some(0) {
            wrong.push(format!("{name}: {:?} {}", out.status.code(), String::from_utf8_lossy(&out.stderr)));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A `let` in a block writes the variable an outer block declared, so the loop's
/// value is read through the outer name too. It printed a tensor handle.
#[test]
fn a_block_let_of_an_outer_name_does_not_hide_the_reuse() {
    let src = "let k = 7\nif true:\n    let k = 5\n    for k in ones([2, 2]):\n        pass\nprint(k)\n";
    let out = nsl(src, &["check"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("cannot be used here"), "{stderr}");
}

/// A `match` arm's name, an outer loop's and a body's parameter are variables of
/// their own: a loop inside reaches no further. A later `let` in the block gives
/// the variable its type back. Each of these runs correctly.
#[test]
fn a_reuse_stops_at_a_variable_of_its_own() {
    let mut wrong = Vec::new();
    for (name, src) in [
        ("match arm", "let k = 7\nmatch \"abc\":\n    case k:\n        for k in [1.5]:\n            print(k)\nprint(k + 1)\n"),
        ("match arm in a loop", "let k = 7\nfor i in range(2):\n    match \"q\":\n        case k:\n            for k in [\"a\"]:\n                print(k)\n    print(k + 1)\n"),
        ("outer loop's name", "let line = 0\nfor line in [\"a b\", \"c d\"]:\n    for line in line.split(\" \"):\n        print(line)\n"),
        ("let again in the block", "let k = 7\nif true:\n    let k = 5\n    for k in [\"a\"]:\n        pass\n    let k = 6\n    print(k)\nprint(k)\n"),
        (
            "step and callback parameters",
            "model Linear:\n    w: Tensor = ones([2, 1])\n\n    fn forward(self, x: Tensor) -> Tensor:\n        return x @ self.w\n\n\
             let m = Linear()\nlet batch = \"full\"\nlet step = 100\ntrain(model = m, epochs = 2):\n    optimizer: AdamW(lr = 0.001)\n    \
             step(batch):\n        for batch in range(2):\n            print(batch)\n        let loss = sum(m.forward(ones([4, 2])))\n    \
             callbacks:\n        on_step(step, loss):\n            for step in [\"a\"]:\n                print(step)\nprint(batch)\nprint(step + 1)\n",
        ),
    ] {
        let out = nsl(src, &["check"]);
        if out.status.code() != Some(0) {
            wrong.push(format!("{name}: {:?} {}", out.status.code(), String::from_utf8_lossy(&out.stderr)));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
