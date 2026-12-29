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
