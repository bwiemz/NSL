//! A function hands back what its signature says, and a call passes what its
//! callee takes, or it is a compile error.
//!
//! `fn double(x: int) -> int:` with `x * 2` as its body compiled and died with
//! SIGILL (`-> float` and `-> bool` printed zero and false). A model method
//! that did not declare `self` could not say `self.w`, one with no parameters
//! panicked the compiler, and `m(x)` was not held to `forward`'s parameters:
//! all of these, and `return self.reset()` in a `-> void` method, ended in
//! Cranelift's verifier or worse.

use std::path::PathBuf;
use std::process::{Command, Output};

fn workspace_root() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

/// Run `nsl <command>` on the first of `files`, the others beside it.
fn nsl(command: &str, files: &[(&str, &str)], args: &[&str]) -> Output {
    let dir = tempfile::tempdir().unwrap();
    for (name, source) in files {
        std::fs::write(dir.path().join(name), source).unwrap();
    }
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .env("NSL_STDLIB_PATH", workspace_root().join("stdlib"))
        // Says whether source AD compiled a gradient or fell back to the tape.
        .env("NSL_LOG", "info")
        .current_dir(dir.path())
        .arg(command)
        .arg(files[0].0)
        .args(args)
        .output()
        .unwrap()
}

fn lines(source: &str, args: &[&str]) -> Vec<String> {
    let out = nsl("run", &[("prog.nsl", source)], args);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "run failed:\n{source}\n{stderr}");
    // Under `--source-ad` the gradient has to be source AD's, not the tape's.
    assert!(!stderr.contains("falling back"), "source AD was not used:\n{stderr}");
    String::from_utf8_lossy(&out.stdout).lines().map(|l| l.trim().to_string()).collect()
}

/// `command` is `check`, or `build` where imports have to be loaded.
fn refused_by(command: &str, files: &[(&str, &str)], message: &str) {
    let out = nsl(command, files, &[]);
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let source = files[0].1;
    assert!(!out.status.success(), "{command} accepted:\n{source}");
    assert!(text.contains(message), "{source}: want `{message}`, got:\n{text}");
    assert!(!text.contains("panicked"), "{source}: the compiler panicked:\n{text}");
}

fn refused(source: &str, message: &str) {
    refused_by("check", &[("prog.nsl", source)], message);
}

#[test]
fn a_body_that_can_end_without_a_return_is_a_compile_error() {
    let missing = "function `f` is missing a `return`";
    for body in [
        // A trailing expression is not a return value.
        "fn f(x: int) -> int:\n    x * 2\n",
        "fn f(x: Tensor) -> Tensor:\n    x * 2.0\n",
        "fn f(x: float) -> float:\n    let y = x * 2.0\n",
        // One path of an `if` or a `match`.
        "fn f(x: int) -> str:\n    if x > 0:\n        return \"a\"\n",
        "fn f(x: int) -> str:\n    if x > 0:\n        return \"a\"\n    else:\n        print(x)\n",
        "fn f(x: int) -> str:\n    if x > 0:\n        return \"a\"\n    elif x < 0:\n        return \"b\"\n",
        "fn f(x: int) -> bool:\n    match x:\n        case 0:\n            return true\n",
        "fn f(x: int) -> bool:\n    match x:\n        case 0:\n            return true\n        case _:\n            print(x)\n",
        "fn f(x: int) -> bool:\n    match x:\n        case _ if x > 0:\n            return true\n",
        "fn f(x: bool) -> int:\n    match x:\n        case true:\n            return 1\n",
        "enum E:\n    A\n    B\nfn f(e: E) -> int:\n    match e:\n        case A:\n            return 1\n",
        "enum E:\n    A\n    B\nfn f(e: E) -> int:\n    match e:\n        case A:\n            return 1\n        case B if true:\n            return 2\n",
        // A loop can finish, and `break` leaves `while true`.
        "fn f(n: int) -> int:\n    for i in range(n):\n        return i\n",
        "fn f(n: int) -> int:\n    while n > 0:\n        return n\n",
        "fn f(n: int) -> int:\n    while true:\n        if n > 0:\n            break\n        return n\n",
        "fn f(n: int) -> int:\n    while true:\n        match n:\n            case 0:\n                break\n            case _:\n                return n\n",
        // `assert` comes back unless its condition is a constant false, and a
        // function of the program called `exit` is not the builtin.
        "fn f(x: int) -> int:\n    assert(x > 0)\n",
        "fn exit(code: int):\n    print(code)\nfn f(x: int) -> int:\n    exit(x)\n",
    ] {
        refused(&format!("{body}print(1)\n"), missing);
    }
    refused(
        "model M:\n    w: Tensor = ones([2])\n    fn forward(self, x: Tensor) -> Tensor:\n        x * self.w\n",
        "method `M.forward` is missing a `return`",
    );
    refused("fn f(x: int) -> int:\n    x * 2\n", "this value is discarded: write `return` before it");
}

#[test]
fn a_body_that_cannot_end_without_a_return_runs() {
    let out = lines(
        r#"enum E:
    A
    B

fn chain(x: int) -> str:
    if x > 0:
        return "pos"
    elif x < 0:
        return "neg"
    else:
        return "zero"

fn variants(e: E) -> int:
    match e:
        case A:
            return 1
        case B:
            return 2

fn both(b: bool) -> int:
    match b:
        case true:
            return 1
        case false:
            return 0

fn rest(x: int) -> int:
    match x:
        case 0 | 1:
            return 10
        case other:
            return other

fn forever(n: int) -> int:
    let i = 0
    while true:
        for j in range(3):
            if j == 1:
                break
        if i == n:
            return i
        i = i + 1

fn stops(x: int) -> int:
    if x > 0:
        return x
    else:
        exit(3)

fn fails(x: int) -> int:
    if x > 0:
        return x
    assert(false, "not positive")

fn quiet(x: int):
    if x > 0:
        return
    print(x)

print(chain(1))
print(chain(-1))
print(chain(0))
print(variants(E.B))
print(both(false))
print(rest(1))
print(rest(7))
print(forever(4))
print(stops(5))
print(fails(6))
quiet(0)
"#,
        &[],
    );
    assert_eq!(out, ["pos", "neg", "zero", "2", "0", "10", "7", "4", "5", "6", "0"]);
}

/// Spec §4 declares methods without `self` and reads `self.w` in them.
#[test]
fn a_method_need_not_declare_self() {
    let source = r#"model Inner:
    w: Tensor = full([2, 2], 0.5)

    fn forward(x: Tensor) -> Tensor:
        return x @ self.w

model Net:
    inner: Inner = Inner()
    bias: Tensor = full([2, 2], 0.25)

    fn count() -> int:
        return 2

    fn scale(k: float) -> Tensor:
        return self.bias * k

    fn shift(x: Tensor) -> Tensor:
        return x + self.scale(2.0)

    fn forward(x: Tensor) -> Tensor:
        return self.shift(self.inner.forward(x))

let net = Net()
let x = ones([2, 2])
for i in range(3):
    print(net.scale(4.0).sum().item())
print(net.count())
print(net(x))
print(net.bias)
let (value, g) = grad(x):
    sum(net.forward(x))
print(value)
print(g)
"#;
    let expected = [
        "4",
        "4",
        "4",
        "2",
        "tensor([[1.5, 1.5], [1.5, 1.5]])",
        "tensor([[0.25, 0.25], [0.25, 0.25]])",
        "6.0",
        "tensor([[1.0, 1.0], [1.0, 1.0]])",
    ];
    assert_eq!(lines(source, &[]), expected);
    assert_eq!(lines(source, &["--source-ad"]), expected);
}

#[test]
fn self_anywhere_but_first_in_a_method_is_a_compile_error() {
    refused(
        "model M:\n    w: Tensor = ones([2])\n    fn forward(x: Tensor, self) -> Tensor:\n        return x\n",
        "`self` is the model the method is called on",
    );
    for head in ["fn f(self):", "fn f(x, self):"] {
        refused(&format!("{head}\n    print(1)\n"), "`f` is not a method");
    }
}

#[test]
fn a_call_is_held_to_the_parameters_of_what_it_calls() {
    let model = "model M:\n    w: Tensor = ones([2])\n    fn forward(x, y) -> Tensor:\n        return x + y\n\
                 let m = M()\nlet a = ones([2])\n";
    for (call, message) in [
        ("m(a)", "too few arguments: expected 2, got 1"),
        ("m(a, a, a)", "too many arguments: expected 2, got 3"),
        ("m.forward(a)", "too few arguments: expected 2, got 1"),
        ("m(a, 2.5)", "argument 2 is float, but the function's parameter has no type"),
        ("m.forward(2.5, a)", "argument 1 is float, but the function's parameter has no type"),
        ("m(y = a, x = a)", "argument `y` of `m` is passed in position 1"),
    ] {
        refused(&format!("{model}print({call})\n"), message);
    }
    refused(
        "model M:\n    w: Tensor = ones([2])\n    fn forward(x: float) -> float:\n        return x\n\
         let m = M()\nprint(m(ones([2])))\n",
        "argument 1: expected float",
    );
    let library = ("lib.nsl", "fn add(x, y) -> Tensor:\n    return x + y\n");
    for (call, message) in [
        ("k.add(ones([2]))", "too few arguments: expected 2, got 1"),
        ("k.add(2.5, ones([2]))", "argument 1 is float"),
    ] {
        let main = format!("import lib as k\nprint({call})\n");
        refused_by("build", &[("prog.nsl", &main), library], message);
    }
}

#[test]
fn a_void_method_may_return_a_call_that_returns_nothing() {
    let out = lines(
        r#"model M:
    w: Tensor = ones([2])

    fn reset(self) -> void:
        print("reset")

    fn again(self) -> void:
        return self.reset()

    fn say(self) -> void:
        return print(1)

let m = M()
m.again()
m.say()
"#,
        &[],
    );
    assert_eq!(out, ["reset", "1"]);
}
