//! A function hands back what its signature says, and a call passes what its
//! callee takes, or it is a compile error.
//!
//! `fn double(x: int) -> int:` with `x * 2` as its body compiled and died with
//! SIGILL (`-> float` and `-> bool` printed zero and false). A model method
//! that did not declare `self` could not say `self.w`, one with no parameters
//! panicked the compiler, and `m(x)` was not held to `forward`'s count:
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
    lines_of(&[("prog.nsl", source)], args)
}

fn lines_of(files: &[(&str, &str)], args: &[&str]) -> Vec<String> {
    let out = nsl("run", files, args);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let source = files[0].1;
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

/// A function above the enum it returns, or `-> _`, has no known type where it
/// is called further up: cases naming every variant still cover it.
#[test]
fn an_exhaustive_match_of_a_value_of_unknown_type_needs_no_return() {
    let out = lines(
        r#"struct S:
    c: Color

fn before_the_enum() -> int:
    match later():
        case Color.Red:
            return 10
        case Color.Green:
            return 20

fn early() -> Color:
    return Color.Red

enum Color:
    Red
    Green

fn call_of_a_later_function() -> int:
    match later():
        case Red:
            return 1
        case Green:
            return 2

fn call_of_a_function_above_the_enum() -> int:
    match early():
        case Red | Green:
            return 3

fn struct_field(s: S) -> int:
    match s.c:
        case Red:
            return 4
        case Green:
            return 5

fn inferred() -> _:
    return Color.Green

fn flag() -> _:
    return false

fn inferred_enum() -> int:
    match inferred():
        case Red:
            return 6
        case Green:
            return 7

fn inferred_bool() -> int:
    match flag():
        case true:
            return 8
        case false:
            return 9

fn later() -> Color:
    return Color.Green

print(before_the_enum())
print(call_of_a_later_function())
print(call_of_a_function_above_the_enum())
print(struct_field(S(Color.Green)))
print(inferred_enum())
print(inferred_bool())
"#,
        &[],
    );
    assert_eq!(out, ["20", "2", "3", "5", "7", "9"]);
    // Cases that leave a value out are still refused.
    let later = "fn f() -> int:\n    match g():\n        case";
    for rest in [
        " A:\n            return 1\nfn g() -> E:\n    return E.B\nenum E:\n    A\n    B\n",
        " true:\n            return 1\nfn g() -> bool:\n    return true\n",
        " 0:\n            return 1\nfn g() -> int:\n    return 0\n",
    ] {
        refused(&format!("{later}{rest}print(f())\n"), "function `f` is missing a `return`");
    }
    refused(
        "enum E:\n    A\n    B\nfn f() -> int:\n    match g():\n        case A:\n            return 1\n\
         fn g() -> E:\n    return E.B\nprint(f())\n",
        "function `f` is missing a `return`",
    );
}

/// `fn f() -> int`, after `decls`, matching what `g` returns: each arm a
/// pattern and the statement it runs.
fn matching(decls: &str, arms: &[(&str, &str)]) -> String {
    let mut source = format!("{decls}fn f() -> int:\n    match g():\n");
    for (pattern, body) in arms {
        source.push_str(&format!("        case {pattern}:\n            {body}\n"));
    }
    source + "print(f())\n"
}

/// Each of these was accepted as exhaustive and ran off the end of `f`.
#[test]
fn a_match_that_leaves_a_value_out_is_refused_whatever_else_has_the_names() {
    let one = ("return 1", "return 2");
    let jobs = "enum Status:\n    Ok\n    Failed\nenum Job:\n    Ok\n    Failed\n    Pending\n\
                fn g() -> _:\n    return Job.Pending\n";
    let two = "enum A:\n    P\n    Q\nenum B:\n    R\n    S\nfn g() -> _:\n    return A.Q\n";
    let flag = "enum E:\n    A\n    B\nfn g() -> _:\n    return false\n";
    // Typed: code generation compares with the tag in the enum a case names.
    let sev = "enum Sev:\n    Low\n    High\nenum Level:\n    Off\n    Low\n    High\n\
               fn g() -> Sev:\n    return Sev.Low\n";
    // Of an unknown subject, a bare `Up` compares with `Other.Up`'s tag.
    let dirs = "enum Dir:\n    Up\n    Down\nenum Other:\n    A\n    B\n    Up\n\
                fn g() -> _:\n    return Dir.Up\n";
    for (decls, first, second) in [
        (jobs, "Job.Ok", "Job.Failed"),
        (jobs, "Ok", "Failed"),
        (two, "P", "R"),
        (flag, "true", "E.B"),
        (flag, "true", "B"),
        (sev, "Level.Low", "Level.High"),
        (dirs, "Up", "Down"),
    ] {
        let source = matching(decls, &[(first, one.0), (second, one.1)]);
        refused(&source, "function `f` is missing a `return`");
    }
    // A later arm that falls through, or leaves `while true`, still counts
    // where the cases above it only seem to cover the subject.
    let e = "enum E:\n    A\n    B\nfn g() -> _:\n    return E.B\n";
    for arms in [["A", "B"], ["E.A", "E.B"]] {
        let arms = [(arms[0], one.0), (arms[1], one.1), ("_", "print(3)")];
        refused(&matching(e, &arms), "function `f` is missing a `return`");
    }
    refused(
        &format!(
            "{e}fn f() -> int:\n    while true:\n        match g():\n            case A:\n                \
             return 1\n            case B:\n                return 2\n            case _:\n                \
             break\nprint(f())\n"
        ),
        "function `f` is missing a `return`",
    );
    // A qualified case says which of two enums with the same names it is.
    let ok = "enum Status:\n    Ok\n    Failed\nenum Job:\n    Ok\n    Failed\n    Pending\n\
              fn g() -> _:\n    return Status.Failed\n";
    let source = matching(ok, &[("Status.Ok", one.0), ("Status.Failed", one.1)]);
    assert_eq!(lines(&source, &[]), ["2"]);
}

/// The same across modules, where the subject's type is unknown: the enum a
/// case is qualified with is the imported one.
#[test]
fn a_match_on_an_imported_enum_of_unknown_type_is_judged_by_the_enum_it_names() {
    let color = "enum Color:\n    Red\n    Green\n    Blue\n";
    // Declared after the function, or not declared as its result at all.
    let late = format!("fn blue() -> Color:\n    return Color.Blue\n{color}");
    let inferred = format!("{color}fn blue() -> _:\n    return Color.Blue\n");
    let paint = "enum Paint:\n    Red\n    Green\n    Blue\n    Black\n";
    let pick = |head: &str, call: &str, owner: &str, variants: &[&str]| {
        let mut source = format!("{head}fn pick() -> str:\n    match {call}():\n");
        for v in variants {
            source.push_str(&format!("        case {owner}{v}:\n            return \"{v}\"\n"));
        }
        source + "print(pick())\n"
    };
    let all = ["Red", "Green", "Blue"];
    let named = "from lib import Color, blue\n";
    for lib in [&late, &inferred] {
        for (head, call, owner) in [
            (named, "blue", "Color."),
            // A local enum with these names and one more is not the subject.
            (&format!("{named}{paint}"), "blue", "Color."),
            ("from lib import *\n", "blue", "Color."),
            ("import lib as c\n", "c.blue", "c.Color."),
            // An enum this module cannot see is not judged.
            ("from lib import blue\n", "blue", "Color."),
        ] {
            let main = pick(head, call, owner, &all);
            assert_eq!(lines_of(&[("prog.nsl", &main), ("lib.nsl", lib)], &[]), ["Blue"]);
        }
        let again = ("again.nsl", "from lib import Color, blue\n");
        let main = pick("from again import Color, blue\n", "blue", "Color.", &all);
        assert_eq!(lines_of(&[("prog.nsl", &main), ("lib.nsl", lib), again], &[]), ["Blue"]);

        for (head, call, owner, variants) in [
            (named, "blue", "Color.", &all[..1]),
            ("import lib as c\n", "c.blue", "c.Color.", &all[..2]),
            // Bare names are tests of `Mine`'s tags, and `Color` has them too.
            (&format!("{named}enum Mine:\n    Red\n    Green\n"), "blue", "", &all[..2]),
        ] {
            let main = pick(head, call, owner, variants);
            let files = [("prog.nsl", main.as_str()), ("lib.nsl", lib.as_str())];
            refused_by("build", &files, "function `pick` is missing a `return`");
        }
    }
}

/// `m(x)` runs whatever `forward`'s parameters are declared as, where the value
/// can be passed at all.
#[test]
fn an_instance_call_is_not_held_to_the_types_of_forward() {
    let out = lines(
        r#"enum Tag:
    A
    B

model Embed:
    table: Tensor = ones([16, 4])

    fn forward(self, ids: Tensor<[batch, seq], int32>) -> Tensor:
        return embedding_lookup(self.table, ids)

model Half:
    fn forward(self, x: Tensor<[2, 2], bf16>) -> Tensor:
        return x * 2.0

model Single:
    fn forward(self, x: Tensor<[2], fp32>) -> Tensor:
        return x * 2.0

model Fixed:
    fn forward(self, x: Tensor<[4, 8], fp32>) -> Tensor:
        return x * 2.0

model Masked:
    fn apply(self, x: Tensor, mask) -> Tensor:
        return x * mask

    fn forward(self, x: Tensor, mask: Optional<Tensor>) -> Tensor:
        if mask != none:
            return self.apply(x, mask)
        return x

model Position:
    fn forward(self, x: int, pos: Optional<int>) -> int:
        if pos != none:
            return x + 1
        return x

model Rate:
    fn forward(self, x: int, rate: Optional<float>) -> int:
        return x

model Code:
    fn forward(self, x: int) -> int:
        return x

model Plain:
    fn forward(self, x) -> Tensor:
        return x * 2.0

model Sum:
    fn forward(self, xs: List<float>) -> float:
        return xs[0] + xs[1]

let embed = Embed()
let half = Half()
let single = Single()
let fixed = Fixed()
let masked = Masked()
let position = Position()
let rate = Rate()
let code = Code()
let plain = Plain()
let total = Sum()
print(embed(randint(0, 10, [2, 3])).shape)
print(half(ones([2, 2])).sum().item())
print(single(ones([2]).to(f64)).sum().item())
print(fixed(ones([2, 8])).sum().item())
print(masked(ones([2]), ones([2]) * 3.0).sum().item())
print(masked(ones([2]), none).sum().item())
print(position(3, 3))
print(position(7, none))
print(rate(5, 2))
print(code(Tag.B))
print(plain(input = ones([2])).sum().item())
print(total([1, 2]))
"#,
        &[],
    );
    assert_eq!(out, ["[2, 3, 4]", "8", "4", "32", "6", "2", "4", "7", "5", "1", "4", "3"]);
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
    // What cannot be passed: a float for anything else, an address for a
    // number, an int for a bool.
    for (param, arg, message) in [
        ("float", "ones([2])", "argument 1: expected float"),
        ("int", "ones([2])", "argument 1: expected int"),
        ("int", "\"a\"", "argument 1: expected int"),
        ("int", "2.5", "argument 1: expected int"),
        ("Optional<float>", "2.5", "argument 1: expected float?"),
        ("Tensor", "2.5", "argument 1: expected Tensor"),
        ("bool", "1", "argument 1: expected bool"),
    ] {
        refused(
            &format!(
                "model M:\n    fn forward(self, x: {param}):\n        print(1)\n\
                 let m = M()\nm({arg})\n"
            ),
            message,
        );
    }
    refused(&format!("{model}print(m(x = a, x = a))\n"), "argument `x` of `m` is passed in position 2");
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
