//! Calling a model instance runs its `forward`, however the instance is
//! written: a field, a model array's or a list's element, a struct field, a
//! constructor's result.
//!
//! Only a bare name did. `self.layer(x)` and `self.blocks[0](x)` typed as the
//! model ("expected Tensor, got Linear"), and `m.layer(x)` asked for a method
//! called `layer`.

use std::path::PathBuf;
use std::process::{Command, Output};

fn workspace_root() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

fn run_files(files: &[(&str, &str)], args: &[&str]) -> Output {
    nsl("run", files, args)
}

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

fn stdout(out: Output) -> String {
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "run failed:\n{stderr}");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// The program with `§` written as `.forward` and as nothing prints the same,
/// which is returned.
fn same_as_explicit(source: &str, args: &[&str]) -> String {
    let explicit = stdout(run_files(&[("main.nsl", &source.replace('§', ".forward"))], args));
    let implicit = stdout(run_files(&[("main.nsl", &source.replace('§', ""))], args));
    assert_eq!(implicit, explicit, "{args:?}: without `.forward` the program prints otherwise");
    implicit
}

const LAYERS: &str = r#"model Scale:
    w: Tensor = full([2, 2], 0.5)
    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

struct Holder:
    s: Scale

fn make() -> Scale:
    return Scale()
"#;

#[test]
fn every_way_of_writing_an_instance_calls_forward() {
    let out = same_as_explicit(
        &format!(
            r#"{LAYERS}
model Net:
    one: Scale = Scale()
    blocks: [Scale; 3] = Scale()
    fn forward(self, x: Tensor) -> Tensor:
        let h = self.one§(x)
        let mut_i = 1
        h = self.blocks[0]§(h) + (self.blocks[mut_i])§(h) + self.blocks[mut_i + 1]§(h)
        for block in self.blocks:
            h = block(h)
        return gelu(h)

let m = Net()
let x = ones([1, 2])
print(m§(x))
print(m.one§(x))
print(m.blocks[2]§(x))
let layers = [Scale(), Scale()]
print(layers[1]§(x))
let h = Holder(s = Scale())
print(h.s§(x))
print(Scale()§(x))
print(make()§(x))
print(float(m.one§(x).sum().item()) + 1.0)
"#
        ),
        &[],
    );
    assert_eq!(out.lines().count(), 8, "{out}");
    assert_eq!(out.lines().nth(2), Some("tensor([[1.0, 1.0]])"), "{out}");
    assert_eq!(out.lines().last(), Some("3"), "{out}");
}

/// The gradient and the optimizer see the parameters reached through the call,
/// on the tape and under source AD.
#[test]
fn training_through_the_call_matches_forward() {
    let source = format!(
        r#"{LAYERS}
model Net:
    one: Scale = Scale()
    blocks: [Scale; 2] = Scale()
    fn forward(self, x: Tensor) -> Tensor:
        let h = self.one§(x)
        for i in range(2):
            h = self.blocks[i]§(h)
        return h

let m = Net()
let data = full([2, 2], 0.25)
train(model = m, epochs = 3):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let loss = m§(data).sum()
        print(loss.item())

print(m.one.w)
print(m.blocks[1].w)
let x = ones([1, 2])
let (value, g) = grad(x):
    (m.blocks[0]§(x) * m.one§(x)).sum()
print(g)
"#
    );
    for args in [&[][..], &["--source-ad"][..]] {
        let out = same_as_explicit(&source, args);
        let losses: Vec<f64> = out.lines().take(3).map(|l| l.parse().unwrap()).collect();
        assert!(losses[2] < losses[1] && losses[1] < losses[0], "{args:?}: nothing learned: {out}");
    }
}

/// Source AD differentiates through `self.field(x)` as it does through
/// `self.field.forward(x)`, and does not fall back to the tape.
#[test]
fn source_ad_differentiates_through_field_calls_without_forward() {
    let source = format!(
        r#"{LAYERS}
model Net:
    one: Scale = Scale()
    two: Scale = Scale()
    fn forward(self, x: Tensor) -> Tensor:
        let h = self.one§(x)
        return self.two§(h)

let m = Net()
let data = full([2, 2], 0.25)
train(model = m, epochs = 3):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let loss = sum(m.forward(data))

print(m.one.w)
let x = ones([1, 2])
let (value, g) = grad(x):
    sum(m.forward(x))
print(g)
"#
    );
    let tape = same_as_explicit(&source, &[]);
    for written in ["", ".forward"] {
        let out = run_files(&[("main.nsl", &source.replace('§', written))], &["--source-ad"]);
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert_eq!(stdout(out), tape, "{written:?}");
        assert!(stderr.contains("source AD gradient summary: 2/2"), "{written:?}: {stderr}");
        assert!(!stderr.contains("falling back"), "{written:?}: {stderr}");
    }
}

/// `forward` may keep the tensor it is given; the field still holds it after
/// the call's temporaries are released.
#[test]
fn an_argument_that_forward_keeps_stays_alive() {
    let out = same_as_explicit(
        r#"model Keep:
    last: Tensor = zeros([2, 2])
    fn forward(self, x: Tensor) -> Tensor:
        self.last = x
        return x * 2.0

model Net:
    k: Keep = Keep()
    keeps: [Keep; 2] = Keep()
    fn forward(self, x: Tensor) -> Tensor:
        let a = self.k§(x * 3.0)
        let b = self.keeps[1]§(x + 1.0)
        return a + b

let m = Net()
let x = ones([2, 2])
let y = m§(x)
for i in range(20):
    let junk = full([2, 2], 9.0) * 9.0
    y = m§(x * float(i))
print(y)
print(m.k.last)
print(m.keeps[1].last)
"#,
        &[],
    );
    assert_eq!(
        out,
        "tensor([[154.0, 154.0], [154.0, 154.0]])\ntensor([[57.0, 57.0], [57.0, 57.0]])\ntensor([[20.0, 20.0], [20.0, 20.0]])\n"
    );
}

/// The same across modules, where a constructor written `lib.Scale()` stays a
/// constructor.
#[test]
fn instances_of_an_imported_model_are_called_too() {
    let lib = r#"model Scale:
    w: Tensor = full([2, 2], 0.5)
    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

model Pair:
    a: Scale = Scale()
    fn forward(self, x: Tensor) -> Tensor:
        return self.a(x)
"#;
    let main = r#"from lib import Scale, Pair
import lib as lib

model Net:
    blocks: [Scale; 2] = Scale()
    pair: Pair = Pair()
    fn forward(self, x: Tensor) -> Tensor:
        let h = self.blocks[0](x) + self.pair(x) + self.pair.a(x)
        return h

let m = Net()
let other = lib.Scale()
let x = ones([1, 2])
print(m(x))
print(other(x))
print(lib.Scale()(x))
"#;
    let out = stdout(run_files(&[("main.nsl", main), ("lib.nsl", lib)], &[]));
    assert_eq!(out, "tensor([[3.0, 3.0]])\ntensor([[1.0, 1.0]])\ntensor([[1.0, 1.0]])\n");
}

/// A model's name in a list is the class, not an instance: calling an element
/// stays the compile error it was, rather than a `forward` on no instance.
#[test]
fn a_class_in_a_list_is_not_an_instance() {
    let out = run_files(
        &[(
            "main.nsl",
            "model M:\n    w: Tensor = ones([2])\n    fn forward(self) -> Tensor:\n        return self.w\nlet classes = [M]\nprint(classes[0]())\n",
        )],
        &[],
    );
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("cannot call"), "{stderr}");
}

const CLASS: &str = r#"model Scale:
    w: Tensor = full([2, 2], 0.5)
    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w
    fn double(n: int) -> int:
        return n * 2
struct Holder:
    c: Scale
model Outer:
    c: Scale
    fn forward(self, x: Tensor) -> Tensor:
        return self.c(x)
let x = ones([2, 2])
"#;

/// A model's name used as a value is the class: it has no parameters, so
/// calling it, reading a field of it or putting it where an instance goes is a
/// compile error. Run as `forward`, it took the constructor's machine code for
/// the model.
#[test]
fn a_model_class_is_never_taken_for_an_instance() {
    let cannot = "cannot call the class Scale";
    for (program, message) in [
        ("let l = []\nl.append(Scale)\nprint(l[0](x))\n", cannot),
        ("fn pick() -> Scale:\n    return Scale\nprint(pick()(x))\n", "got class Scale"),
        ("let h = Holder(c = Scale)\nprint(h.c(x))\n", "got class Scale"),
        ("let d = {\"a\": Scale()}\nd[\"b\"] = Scale\nprint(d[\"b\"](x))\n", "got class Scale"),
        ("let l = [Scale()]\nl.append(Scale)\nprint(l[1](x))\n", "cannot append class Scale"),
        ("let f = true\nprint((Scale if f else Scale)(x))\n", cannot),
        ("let C = Scale\nprint((C)(x))\n", cannot),
        ("let C = Scale\nlet l = [C]\nprint(l[0](x))\n", cannot),
        ("print((Scale)(x))\n", cannot),
        ("let C = Scale\nlet c = C()\nprint(c.w)\n", cannot),
        ("print(Scale.w)\n", "`Scale` is the model class"),
        ("print(Scale.forward(x))\n", "`Scale` is the model class"),
        ("fn run(m: Scale) -> Tensor:\n    return m(x)\nprint(run(Scale))\n", "got class Scale"),
        ("fn run(m) -> Tensor:\n    return m(x)\nprint(run(Scale))\n", "is the class Scale"),
        ("print(Outer(c = Scale)(x))\n", "passed the class Scale"),
        (
            "model Net:\n    one: Scale = Scale\n    fn forward(self, x: Tensor) -> Tensor:\n        return self.one(x)\nprint(Net()(x))\n",
            "its initializer is class Scale",
        ),
        (
            "model Net:\n    two: [Scale; 2] = Scale\n    fn forward(self, x: Tensor) -> Tensor:\n        return self.two[0](x)\nprint(Net()(x))\n",
            "class Scale",
        ),
    ] {
        let out = nsl("check", &[("main.nsl", &format!("{CLASS}{program}"))], &[]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{program}: {stderr}");
        assert!(stderr.contains(message), "{program}: want `{message}`, got:\n{stderr}");
    }
}

/// A model with no field and no method that takes `self` is a namespace for
/// its functions: its class is as good as an instance, wherever one goes.
#[test]
fn a_model_used_as_a_namespace_goes_where_an_instance_does() {
    let program = r#"model MathUtil:
    fn square(x: int) -> int:
        return x * x

model Loss:
    fn forward(pred: Tensor, target: Tensor) -> Tensor:
        return mean((pred - target) * (pred - target))

fn apply(u: MathUtil, v: int) -> int:
    return u.square(v)

struct Cfg:
    u: MathUtil

fn pick() -> MathUtil:
    return MathUtil

model Net:
    util: MathUtil = MathUtil
    fn forward(self, x: int) -> int:
        return self.util.square(x) + 1

print(apply(MathUtil, 3))
print(Cfg(MathUtil).u.square(4))
let t: MathUtil = MathUtil
print(t.square(5))
print(pick().square(6))
let m = Net()
print(m(3))
print(Loss.forward(ones([2]), zeros([2])))
"#;
    let out = stdout(run_files(&[("main.nsl", program)], &[]));
    assert_eq!(out, "9\n16\n25\n36\n10\n1.0\n");
}

/// A `forward` without `self` needs no instance, also in a model that has
/// fields, declared here or imported.
#[test]
fn a_forward_without_self_is_called_on_the_class() {
    let lib = r#"model Kept:
    w: Tensor = ones([2])
    fn forward(a: int, b: int) -> int:
        return a * b
"#;
    let main = r#"from lib import Kept
import lib as other
model Local:
    w: Tensor = ones([2])
    fn forward(a: int, b: int) -> int:
        return a + b

print(Local.forward(2, 5))
print(Kept.forward(2, 5))
print(other.Kept.forward(3, 5))
"#;
    let out = stdout(run_files(&[("main.nsl", main), ("lib.nsl", lib)], &[]));
    assert_eq!(out, "7\n10\n15\n");
}

/// The class passed to a parameter with no type: the function is given a copy
/// in which the parameter is the class, so its functions can be called.
#[test]
fn a_class_passed_to_an_untyped_parameter_runs_its_functions() {
    let lib = r#"fn size(t) -> int:
    return t.add(1, 2)

fn through(t, n: int) -> int:
    if n > 0:
        return through(t, n - 1) + size(t)
    return size(t)
"#;
    let main = r#"from lib import size, through
import lib as other
model Tok:
    k: int = 1
    fn add(a: int, b: int) -> int:
        return a + b
    fn forward(self, x: int) -> int:
        return x + self.k

model Mul:
    k: int = 1
    fn add(a: int, b: int) -> int:
        return a * b
    fn forward(self, x: int) -> int:
        return x + self.k

fn mine(t) -> int:
    return t.add(10, 20)

fn both(a, n: int, b) -> int:
    return a.add(n, 1) + b.add(n, 1)

fn ignored(t) -> int:
    return 7

print(size(Tok))
print(size(t=Tok))
print(Tok |> size)
print(Mul |> mine)
print(other.size(Mul))
print(through(Tok, 2))
print(mine(Tok))
print(mine(Tok()))
print(both(Tok, 4, Mul))
print(both(Tok(), 4, Mul))
print(both(Mul, 4, Tok()))
print(ignored(Tok))
"#;
    let out = stdout(run_files(&[("main.nsl", main), ("lib.nsl", lib)], &[]));
    assert_eq!(out, "3\n3\n3\n200\n2\n9\n30\n30\n9\n9\n9\n7\n");
}

/// What such a function does with the class is checked as it is anywhere.
#[test]
fn a_class_is_not_an_instance_inside_the_function_given_it() {
    for (function, message) in [
        ("fn f(t) -> Tensor:\n    return t(x)\nprint(f(Scale))\n", "is the class Scale"),
        ("fn f(t) -> Tensor:\n    return t.forward(x)\nprint(f(Scale))\n", "is the class Scale"),
        ("fn g(t) -> Tensor:\n    return t(x)\nfn f(t) -> Tensor:\n    return g(t)\nprint(f(Scale))\n", "is the class Scale"),
        ("fn f(t) -> Tensor:\n    let u = t\n    return u.forward(x)\nprint(f(Scale))\n", "needs one"),
        ("fn f(t) -> Tensor:\n    let u = t\n    return u(x)\nprint(f(Scale))\n", "cannot call the class"),
        ("fn f(t):\n    let u = t\n    print(u.w)\nf(Scale)\n", "needs one"),
        ("fn f(t) -> Tensor:\n    return t\nprint(f(Scale))\n", "got class Scale"),
        ("fn f(t):\n    print(relu(t))\nf(Scale)\n", "got class Scale"),
        ("fn f(t):\n    print(x * t)\nf(Scale)\n", "unsupported operand types"),
        // Nothing to give a copy to: a nested function, a function value.
        ("fn f():\n    fn g(t):\n        print(1)\n    g(Scale)\nf()\n", "is the class Scale"),
        ("fn g(t):\n    print(1)\nlet h = g\nh(Scale)\n", "is the class Scale"),
    ] {
        let out = nsl("check", &[("main.nsl", &format!("{CLASS}{function}"))], &[]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{function}: {stderr}");
        assert!(stderr.contains(message), "{function}: want `{message}`, got:\n{stderr}");
    }
}

/// A container of a class and an instance holds what both have.
#[test]
fn a_class_beside_an_instance_keeps_the_functions_of_both() {
    let program = r#"let l = [Scale, Scale()]
print(l[0].double(1) + l[1].double(2))
let d = {"a": Scale(), "b": Scale}
print(d["a"].double(3) + d["b"].double(4))
let c = l[1] if l[0].double(1) == 2 else Scale
print(c.double(5))
let v = Scale
v = Scale()
print(v.double(6))
l.append(Scale())
print(len(l))
"#;
    let out = stdout(run_files(&[("main.nsl", &format!("{CLASS}{program}"))], &[]));
    assert_eq!(out, "6\n14\n10\n12\n3\n");
    for (program, message) in [
        ("let l = [Scale, Scale()]\nprint(l[1](x))\n", "cannot call the class Scale"),
        ("let l = [Scale(), Scale]\nprint(l[0].w)\n", "needs one"),
        ("let l = [Scale(), Scale]\nprint(l[0].forward(x))\n", "needs one"),
    ] {
        let out = nsl("check", &[("main.nsl", &format!("{CLASS}{program}"))], &[]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{program}: {stderr}");
        assert!(stderr.contains(message), "{program}: want `{message}`, got:\n{stderr}");
    }
}

/// Which methods take `self` is part of an imported model too: run without an
/// instance, one read the constructor's machine code as the model.
#[test]
fn a_method_that_takes_self_needs_an_instance_of_an_imported_model_too() {
    let lib = r#"model Enc:
    w: Tensor = full([2], 3.0)
    fn scale(self, x: Tensor) -> Tensor:
        return x * self.w
    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w
"#;
    for main in [
        "from lib import Enc\nprint(Enc.scale(ones([2])))\n",
        "from lib import Enc as E\nprint(E.scale(ones([2])))\n",
        "import lib as l\nprint(l.Enc.scale(ones([2])))\n",
        "from lib import Enc\nfn f(t) -> Tensor:\n    return t.scale(ones([2]))\nprint(f(Enc))\n",
    ] {
        // `check` reads the one file only; a run loads the module.
        let out = run_files(&[("main.nsl", main), ("lib.nsl", lib)], &[]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{main}: {stderr}");
        // The first names the class as the program does, `E` under `as E`.
        assert!(stderr.contains("is the model class") || stderr.contains("is the class Enc"), "{main}: {stderr}");
    }
}

/// `x |> w` in a method multiplies by the field `w`, whatever the module
/// binds under that name.
#[test]
fn a_pipe_into_a_field_is_not_a_call_of_a_module_binding() {
    let program = r#"let w = 3
let b = |x: Tensor| x
model M:
    w: Tensor = full([2, 2], 1.0)
    b: Tensor = full([2, 2], 0.5)
    fn forward(self, x: Tensor) -> Tensor:
        return x |> w |> b

let m = M()
print(m(ones([2, 2])))
"#;
    let out = stdout(run_files(&[("main.nsl", program)], &[]));
    assert_eq!(out, "tensor([[2.0, 2.0], [2.0, 2.0]])\n");
}

/// A class can still be kept in a list or a dict, and its methods without
/// `self` called; a list of instances takes instances.
#[test]
fn containers_of_model_classes_and_static_methods_still_work() {
    let program = r#"let l = [Scale]
l.append(Scale)
l[0] = Scale
let d = {"a": Scale}
d["b"] = Scale
print(len(l) + len(d))
print(Scale.double(4))
let instances = [Scale()]
instances.append(Scale())
instances[0] = Scale()
print(instances[1](x))
"#;
    let out = stdout(run_files(&[("main.nsl", &format!("{CLASS}{program}"))], &[]));
    assert_eq!(out, "4\n8\ntensor([[1.0, 1.0], [1.0, 1.0]])\n");
}

#[test]
fn an_instance_without_forward_cannot_be_called() {
    let out = run_files(
        &[(
            "main.nsl",
            "model M:\n    w: Tensor = ones([2])\n    fn f(self) -> int:\n        return 1\nlet xs = [M()]\nprint(xs[0](1))\n",
        )],
        &[],
    );
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("forward"), "{stderr}");
    assert!(!stderr.contains("panicked"), "{stderr}");
}
