//! Two modules of one program can define the same name.
//!
//! The compiler looked functions, models, structs and enums up by their bare
//! name across every module of a program. A model of the program's own named
//! like a model in an imported file (`MLP`, beside `nsl.nn.layers`'s) stopped
//! the build, two modules' `Scale` models did not link, and when the two
//! definitions agreed about their parameters the program silently used the
//! wrong one: the wrong function, the wrong struct layout, the wrong
//! gradient, a learning-rate schedule of the user's in place of the
//! optimizer's. Each expected value below is worked out by hand from the
//! definition the program names.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// Write `files` (the entry is `main`) and run `nsl <command> main.nsl`.
fn nsl(command: &[&str], files: &[(&str, &str)]) -> (Output, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    for (name, source) in files {
        std::fs::write(dir.path().join(format!("{name}.nsl")), source).unwrap();
    }
    let stdlib = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(command)
        .arg(dir.path().join("main.nsl"))
        .current_dir(dir.path())
        .env("NSL_STDLIB_PATH", stdlib)
        .output()
        .expect("spawn nsl");
    (out, dir)
}

/// The program's output, which must be `expected` line for line.
#[track_caller]
fn prints(flags: &[&str], files: &[(&str, &str)], expected: &[&str]) {
    let mut command = vec!["run"];
    command.extend(flags);
    let (out, _dir) = nsl(&command, files);
    let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "the program failed:\n{stderr}\n{stdout}");
    assert_eq!(stdout.lines().collect::<Vec<_>>(), expected, "stderr:\n{stderr}");
}

/// The numbers the program prints, in order, which must be `expected`.
#[track_caller]
fn numbers(flags: &[&str], files: &[(&str, &str)], expected: &[f64]) {
    let mut command = vec!["run"];
    command.extend(flags);
    let (out, _dir) = nsl(&command, files);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "the program failed:\n{stderr}\n{stdout}");
    let found: Vec<f64> = stdout
        .split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == 'e'))
        .filter_map(|word| word.parse().ok())
        .collect();
    assert_eq!(found.len(), expected.len(), "printed:\n{stdout}");
    for (got, want) in found.iter().zip(expected) {
        assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "printed:\n{stdout}\nwanted {expected:?}");
    }
}

const BOTH_AD: [&[&str]; 2] = [&[], &["--source-ad"]];

/// `nsl.nn.layers` defines `MLP(in, hidden, out)` beside `Linear`.
#[test]
fn a_model_named_like_one_in_an_imported_file() {
    let mlp = "from nsl.nn.layers import Linear
model MLP(n: int, m: int):
    fc: Linear = Linear(n, m)
    fn forward(self, x: Tensor) -> Tensor:
        return self.fc.forward(x)
";
    let main = format!("{mlp}let m = MLP(4, 2)\nprint(m.forward(ones([1, 4])).shape)\n");
    prints(&[], &[("main", &main)], &["[1, 2]"]);
    let main = "from net import MLP\nlet m = MLP(4, 2)\nprint(m.forward(ones([1, 4])).shape)\n";
    prints(&[], &[("net", mlp), ("main", main)], &["[1, 2]"]);
}

#[test]
fn each_module_keeps_its_own_definitions() {
    let scale = |k: &str, f: &str| {
        format!(
            "model Scale(n: int):\n    w: Tensor = full([n], {k})\n    fn forward(self, x: Tensor) -> Tensor:\n        return x * self.w\n\
             fn {f}(x: Tensor) -> Tensor:\n    let s = Scale(2)\n    return s.forward(x)\n"
        )
    };
    let main = "from a import from_a\nfrom b import from_b\nprint(from_a(ones([2])))\nprint(from_b(ones([2])))\n";
    prints(
        &[],
        &[("a", &scale("2.0", "from_a")), ("b", &scale("10.0", "from_b")), ("main", main)],
        &["tensor([2.0, 2.0])", "tensor([10.0, 10.0])"],
    );

    // The struct `make` returns is `a`'s, whose third field is 3.
    let a = "struct Cfg:\n    a: int\n    b: int\n    c: int\nfn make() -> Cfg:\n    return Cfg(1, 2, 3)\n\
             fn third(c: Cfg) -> int:\n    return c.c\n";
    let main = "from a import make, third\nstruct Cfg:\n    c: int\nlet mine = Cfg(7)\nlet theirs = make()\n\
                print(mine.c)\nprint(third(theirs))\nprint(theirs.c)\n";
    prints(&[], &[("a", a), ("main", main)], &["7", "3", "3"]);

    // `b` calls its own `helper`, whichever module the program imports first.
    let a = "fn helper(x: int) -> int:\n    return x + 1\n";
    let b = "fn helper(x: int) -> int:\n    return x + 100\nfn use_b(x: int) -> int:\n    return helper(x)\n";
    for main in [
        "from a import helper\nfrom b import use_b\nprint(helper(1))\nprint(use_b(1))\n",
        "from b import use_b\nfrom a import helper\nprint(helper(1))\nprint(use_b(1))\n",
        "import a as p\nimport b as q\nprint(p.helper(1))\nprint(q.helper(1) - 100 + q.use_b(0))\n",
    ] {
        prints(&[], &[("a", a), ("b", b), ("main", main)], &["2", "101"]);
    }

    let a = "enum Mode:\n    Off\n    On\nfn is_on(m: Mode) -> bool:\n    return m == Mode.On\nfn on() -> Mode:\n    return Mode.On\n";
    let main = "from a import is_on, on\nenum Mode:\n    On\n    Fast\n    Off\nprint(is_on(on()))\nprint(Mode.Off == Mode.On)\n";
    prints(&[], &[("a", a), ("main", main)], &["true", "false"]);
}

/// `from m import f as g` was accepted and `g` was then undefined.
#[test]
fn imports_under_another_name() {
    let scale = |k: &str| {
        format!("model Scale(n: int):\n    w: Tensor = full([n], {k})\n    fn forward(self, x: Tensor) -> Tensor:\n        return x * self.w\n")
    };
    let main = "from a import Scale\nfrom b import Scale as Big\nprint(Scale(2).forward(ones([2])))\nprint(Big(2).forward(ones([2])))\n";
    prints(
        &[],
        &[("a", &scale("2.0")), ("b", &scale("10.0")), ("main", main)],
        &["tensor([2.0, 2.0])", "tensor([10.0, 10.0])"],
    );
    let a = "fn helper(x: int) -> int:\n    return x + 1\n";
    prints(&[], &[("a", a), ("main", "from a import helper as h\nprint(h(x=1))\n")], &["2"]);
}

/// A local variable or parameter named like a renamed definition is still
/// the variable, inside every kind of block.
#[test]
fn names_inside_a_module_resolve_as_written() {
    let a = r#"struct Point:
    x: int
    helper: int
model Scale(n: int, k: float):
    w: Tensor = full([n], k)
    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w
    fn helper(self, x: Tensor) -> Tensor:
        return x + 1000.0
model Stack(n: int):
    layers: [Scale; 2] = [Scale(n, 2.0), Scale(n, 3.0)]
    helper: Scale = Scale(n, 5.0)
    fn forward(self, x: Tensor) -> Tensor:
        let h = x
        for layer in self.layers:
            h = layer.forward(h)
        return self.helper.helper(self.helper.forward(h))
fn helper(x: int) -> int:
    return x + 1
fn origin() -> Point:
    return Point(x=3, helper=helper(1))
fn shadow(helper: int) -> int:
    return helper * 2
fn local() -> int:
    let before = helper(10)
    let helper = before + 5
    return helper
fn branch(c: bool) -> int:
    if c:
        let helper = 7
        return helper
    return helper(20)
fn loops() -> int:
    let total = 0
    for helper in [1, 2, 3]:
        total = total + helper
    return total + sum([helper(v) for v in [1, 2]])
fn m_value() -> int:
    return 41
fn text() -> str:
    return f"helper {helper(1)}"
fn piped(x: int) -> int:
    return x |> helper
fn applied() -> int:
    let f = |x: int| helper(x)
    return f(99)
"#;
    let main = "from a import Stack, helper as bump, origin, shadow, local, branch, loops, m_value, text, piped, applied
struct Point:
    helper: int
model Scale(n: int):
    w: Tensor = full([n], 100.0)
    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w
fn helper(x: int) -> int:
    return 0 - x
print(helper(1))
print(bump(x=1))
let p = origin()
print(p.x)
print(p.helper)
print(Point(9).helper)
print(shadow(helper=4))
print(local())
print(branch(true))
print(branch(false))
print(loops())
print(m_value())
print(text())
print(piped(1))
print(applied())
print(Stack(1).forward(ones([1])))
print(Scale(1).forward(ones([1])))
";
    prints(
        &[],
        &[("a", a), ("main", main)],
        &[
            "-1", "2", "3", "2", "9", "8", "16", "7", "21", "11", "41", "helper 2", "2", "100",
            "tensor([1030.0])", "tensor([100.0])",
        ],
    );
}

/// Source AD took the definition from the wrong module: a model's method
/// inlined from the program's own `Scale` (the loss went to infinity), and a
/// function of the user's named `mse_loss` or `relu` differentiated as the
/// builtin.
#[test]
fn gradients_use_the_definition_the_program_names() {
    // p = 2w with w = [1, 1] and SGD at lr 0.1: loss = p^2 = 4, and each step
    // multiplies w by 1 - 0.1 * 8 * 0.5 * ... = 0.9.
    let a = "model Scale(n: int):\n    w: Tensor = full([n], 2.0)\n    fn forward(self, x: Tensor) -> Tensor:\n        return x * self.w\n\
             model Wrap(n: int):\n    inner: Scale = Scale(n)\n    fn forward(self, x: Tensor) -> Tensor:\n        return self.inner.forward(x)\n";
    let main = "from a import Wrap
model Scale(n: int):
    w: Tensor = full([n], 3.0)
    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w * self.w * 100.0
let m = Wrap(2)
let x = ones([1, 2])
let y = zeros([1, 2])
train(model=m, epochs=3):
    optimizer: SGD(lr=0.1)
    step(batch):
        let p = m.forward(x)
        let loss = mean((p - y) * (p - y))
    callbacks:
        on_step(step, loss):
            print(loss)
";
    for flags in BOTH_AD {
        numbers(flags, &[("a", a), ("main", main)], &[4.0, 3.24, 2.6244]);
    }

    // 100 * mean(w^2) over four ones; d/dw = 200 w / 4.
    let a = "fn mse_loss(p: Tensor, t: Tensor) -> Tensor:\n    return mean((p - t) * (p - t)) * 100.0\n\
             fn relu(x: Tensor) -> Tensor:\n    return x * 7.0\n";
    let main = "from a import mse_loss, relu
let w = ones([2, 2])
let (loss, g) = grad(w):
    mse_loss(w, zeros([2, 2]))
print(loss)
print(g)
let v = ones([2])
let (s, h) = grad(v):
    sum(relu(v))
print(h)
";
    for flags in BOTH_AD {
        numbers(flags, &[("a", a), ("main", main)], &[100.0, 50.0, 50.0, 50.0, 50.0, 7.0, 7.0]);
    }
}

/// The training loop finds the optimizer and the learning-rate schedule by
/// name; a function of the user's with that name was called in their place.
#[test]
fn functions_named_like_the_training_loops_own() {
    let model = "model M:\n    w: Tensor = ones([2])\n    fn forward(self, x: Tensor) -> Tensor:\n        return x * self.w\n\
                 let m = M()\nlet x = ones([1, 2])\n";
    // loss = mean((w x)^2) = 1, and each step scales w by 1 - 0.1 = 0.9.
    let train = |scheduler: &str| {
        format!(
            "train(model=m, epochs=3):\n    optimizer: SGD(lr=0.1)\n{scheduler}    step(batch):\n        let p = m.forward(x)\n        \
             let loss = mean(p * p)\n    callbacks:\n        on_step(step, loss):\n            print(loss)\n"
        )
    };
    let a = "fn sgd_step(x: int) -> int:\n    return x + 1\n";
    let main = format!("from a import sgd_step\n{model}print(sgd_step(1))\n{}", train(""));
    numbers(&[], &[("a", a), ("main", &main)], &[2.0, 1.0, 0.81, 0.6561]);

    let main = format!(
        "fn constant_lr(base: float, step: float) -> float:\n    return 0.0\n{model}{}",
        train("    scheduler: ConstantLR()\n")
    );
    numbers(&[], &[("main", &main)], &[1.0, 0.81, 0.6561]);
}

/// A message about a renamed definition names it as the program does.
#[test]
fn messages_name_definitions_as_written() {
    let a = "struct Point:\n    x: int\n    y: int\nfn origin() -> Point:\n    return Point(y=1, x=2)\n";
    let main = "from a import origin\nstruct Point:\n    x: int\nprint(origin().x)\n";
    let (out, _dir) = nsl(&["run"], &[("a", a), ("main", main)]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "accepted");
    assert!(stderr.contains("of `Point`") && !stderr.contains("__Point"), "{stderr}");
}

/// A renamed `@export` function keeps the C name it was declared with.
#[test]
fn an_exported_function_keeps_its_c_name() {
    // `relu` is a builtin's name, so `a`'s is renamed for the compiler.
    let a = "@export\nfn relu(x: f64) -> f64:\n    return x * 2.0\nfn calls() -> f64:\n    return relu(1.0)\n";
    let main = "from a import calls\nprint(calls())\n";
    prints(&[], &[("a", a), ("main", main)], &["2"]);
    let (out, _dir) = nsl(&["build", "--emit-obj"], &[("a", a), ("main", main)]);
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{text}");
    let objects: Vec<PathBuf> = text
        .split_whitespace()
        .map(|w| PathBuf::from(w.trim_matches(|c| c == '\'' || c == '`')))
        .filter(|p| p.extension().is_some_and(|e| e == "o") && p.exists())
        .collect();
    assert!(!objects.is_empty(), "no objects in:\n{text}");
    let mut exports_relu = false;
    let mut bogus_export_imports = Vec::new();
    for o in &objects {
        use object::{Object, ObjectSymbol};
        let bytes = std::fs::read(o).unwrap();
        let file = object::File::parse(&*bytes).unwrap();
        for s in file.symbols() {
            if s.is_definition() && matches!(s.name(), Ok("relu" | "_relu")) {
                exports_relu = true;
            }
            if s.is_undefined()
                && let Ok(name) = s.name()
                && name.contains("a__relu")
            {
                bogus_export_imports.push(format!("{}: {name}", o.display()));
            }
        }
    }
    for o in &objects {
        let _ = std::fs::remove_file(o);
    }
    assert!(exports_relu, "no object defines `relu`: {objects:?}");
    assert!(
        bogus_export_imports.is_empty(),
        "emitted bogus undefined import(s) for @export fn (breaks Windows COFF link.exe): {bogus_export_imports:?}"
    );
}
