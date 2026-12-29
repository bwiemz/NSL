//! A function that uses an untyped parameter as a model compiles for the model
//! a call passes to it.
//!
//! `nsl.inference.generate.generate(lm, ...)` once called `lm.forward(tokens)`,
//! and no program that used it built: "cannot dispatch '.forward()' on a generic
//! (untyped) value here". `generate` now takes a `(Tensor) -> Tensor` function,
//! so its tests pass a closure; the rest of this file covers untyped parameters.

use std::path::PathBuf;
use std::process::{Command, Output};

use assert_cmd::prelude::*;

fn workspace_root() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

/// Run `nsl <args>` in a directory holding `files`.
fn nsl(files: &[(&str, &str)], args: &[&str]) -> Output {
    let dir = tempfile::tempdir().unwrap();
    for (name, source) in files {
        std::fs::write(dir.path().join(name), source).unwrap();
    }
    Command::cargo_bin("nsl")
        .unwrap()
        .env("NSL_STDLIB_PATH", workspace_root().join("stdlib"))
        .current_dir(dir.path())
        .args(args)
        .output()
        .unwrap()
}

fn succeeds(files: &[(&str, &str)], args: &[&str]) -> String {
    let out = nsl(files, args);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "nsl {args:?} failed:\n{stderr}");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// What running `main.nsl` prints, a line each.
fn run(files: &[(&str, &str)]) -> Vec<String> {
    succeeds(files, &["run", "main.nsl"]).lines().map(str::to_string).collect()
}

/// A model whose next token depends on the last one, and the loop `generate`
/// stands for, written out for it.
const BIGRAM: &str = "\
model Bigram:
    table: Tensor = (arange(0.0, 64.0).reshape([8, 8]) * 13.0) % 17.0

    fn forward(self, ids: Tensor) -> Tensor:
        return embedding_lookup(self.table, ids)

fn greedy(m: Bigram, prompt: Tensor, n: int) -> Tensor:
    let tokens = prompt
    for _ in 0..n:
        let logits = m.forward(tokens)
        let next = argmax(logits.select(-2, -1), -1)
        tokens = tensor_cat([tokens, next.reshape([1])], -1)
    return tokens
";

/// The greedy continuations of `[3, 3]` (ten tokens), and of `[3, 3, 3]` and
/// `[5, 5, 5]` (six), computed with PyTorch from the same table.
const FROM_33: &str = "tensor([3.0, 3.0, 6.0, 4.0, 7.0, 4.0, 7.0, 4.0, 7.0, 4.0, 7.0, 4.0])";
const FROM_333: &str = "tensor([3.0, 3.0, 3.0, 6.0, 4.0, 7.0, 4.0, 7.0, 4.0])";
const FROM_555: &str = "tensor([5.0, 5.0, 5.0, 7.0, 4.0, 7.0, 4.0, 7.0, 4.0])";

/// `top_k = 1` and `temperature = 0` both give the hand-written loop's tokens,
/// for one sequence, a batch of one and a batch of two.
#[test]
fn stdlib_generate_gives_the_tokens_of_a_greedy_loop() {
    let main = format!(
        "from nsl.inference.generate import generate

{BIGRAM}
let m = Bigram()
print(generate(|ids: Tensor| m.forward(ids), full([2], 3.0), 10, 1.0, 1))
print(generate(|ids: Tensor| m.forward(ids), full([2], 3.0), 10, 0.0, 5))
print(greedy(m, full([2], 3.0), 10))
let batch = tensor_cat([full([1, 3], 3.0), full([1, 3], 5.0)], 0)
print(generate(|ids: Tensor| m.forward(ids), batch, 6, 1.0, 1))
print(generate(|ids: Tensor| m.forward(ids), full([1, 3], 5.0), 6, 1.0, 1))
print(greedy(m, full([3], 3.0), 6))
print(greedy(m, full([3], 5.0), 6))
"
    );
    let inner = |t: &str| t.trim_start_matches("tensor(").trim_end_matches(')').to_string();
    assert_eq!(
        run(&[("main.nsl", &main)]),
        [
            FROM_33.to_string(),
            FROM_33.to_string(),
            FROM_33.to_string(),
            format!("tensor([{}, {}])", inner(FROM_333), inner(FROM_555)),
            format!("tensor([{}])", inner(FROM_555)),
            FROM_333.to_string(),
            FROM_555.to_string(),
        ]
    );
}

/// The model in a module of its own, and built from the standard library's
/// layers. A sampled draw repeats with its seed.
#[test]
fn stdlib_generate_runs_an_imported_transformer() {
    let lm = "\
from nsl.nn.layers import Embedding, Linear
from nsl.nn.transformer import TransformerBlock

model LM:
    embed: Embedding = Embedding(16, 8)
    block: TransformerBlock = TransformerBlock(8, 2)
    head: Linear = Linear(8, 16)

    fn forward(self, ids: Tensor) -> Tensor:
        return self.head.forward(self.block.forward(self.embed.forward(ids)))
";
    let main = "\
from nsl.inference.generate import generate
from lm import LM

@no_grad
fn greedy(m: LM, prompt: Tensor, n: int) -> Tensor:
    let tokens = prompt
    for _ in 0..n:
        let logits = m.forward(tokens)
        let next = argmax(logits.select(-2, -1), -1)
        tokens = tensor_cat([tokens, next.reshape([1])], -1)
    return tokens

manual_seed(3)
let m = LM()
let prompt = arange(1.0, 4.0)
print(generate(|ids: Tensor| m.forward(ids), prompt, 24, 1.0, 1))
print(greedy(m, prompt, 24))
manual_seed(5)
print(generate(|ids: Tensor| m.forward(ids), prompt, 12, 1.5, 6))
manual_seed(5)
print(generate(|ids: Tensor| m.forward(ids), prompt, 12, 1.5, 6))
";
    let out = run(&[("lm.nsl", lm), ("main.nsl", main)]);
    assert_eq!(out.len(), 4, "{out:?}");
    assert_eq!(out[0], out[1], "generate and the loop");
    assert_eq!(out[0].split(',').count(), 27, "{}", out[0]);
    assert_eq!(out[2], out[3], "the same seed");
}

/// Importing `generate` and passing it no model leaves nothing to compile for.
#[test]
fn an_uncalled_generic_function_does_not_stop_a_build() {
    let main = "from nsl.inference.generate import generate\nprint(1)\n";
    assert_eq!(run(&[("main.nsl", main)]), ["1"]);
}

/// Calls through names, aliases, module aliases, pipes, recursion, other
/// generic functions and method bodies, with models from the program and from
/// another module.
#[test]
fn each_call_gets_the_copy_for_its_models() {
    let lib = "\
fn run(m, x: Tensor) -> Tensor:
    return m.forward(x)

fn twice(m, x: Tensor) -> Tensor:
    return run(m, run(m, x))

fn repeat(m, x: Tensor, n: int) -> Tensor:
    if n == 0:
        return x
    return repeat(m, m.forward(x), n - 1)

fn called(m, x: Tensor) -> Tensor:
    return m(x)

fn pair(a, b, x: Tensor) -> Tensor:
    return a.forward(x) - b.forward(x)

fn probe(m) -> Tensor:
    return m.forward(full([2], 1.0))

fn within(m, x: Tensor) -> Tensor:
    let g = |y| m.forward(y)
    return g(x) + g(x)
";
    let models = "\
model Scale(k: float):
    w: Tensor = full([2], k)

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

model Shift:
    b: Tensor = full([2], 10.0)

    fn forward(self, x: Tensor) -> Tensor:
        return x + self.b
";
    let main = "\
from lib import run, twice, repeat, called, pair, probe, within
from lib import run as go
import lib as l
from models import Scale, Shift

model Neg:
    z: Tensor = full([2], 0.0)

    fn forward(self, x: Tensor) -> Tensor:
        return self.z - x

model Wrap:
    inner: Neg = Neg()

    fn forward(self, x: Tensor) -> Tensor:
        return run(self.inner, x)

    fn again(self, x: Tensor) -> Tensor:
        return run(self, x)

fn mine(m, x: Tensor) -> Tensor:
    return m.forward(x) + 1.0

let s = Scale(3.0)
let h = Shift()
let x = full([2], 2.0)
print(run(s, x))
print(go(h, x))
print(l.run(Neg(), x))
print(twice(s, x))
print(repeat(s, x, 3))
print(called(h, x))
print(pair(s, h, x))
print(pair(h, s, x))
print(h |> probe)
print(within(s, x))
print(Wrap().again(x))
print(mine(s, x))
print(mine(h, x))
";
    let values = [6.0, 12.0, -2.0, 18.0, 54.0, 12.0, -6.0, 6.0, 11.0, 12.0, -2.0, 7.0, 13.0];
    let expected: Vec<String> = values.iter().map(|v| format!("tensor([{v:.1}, {v:.1}])")).collect();
    let files = [("lib.nsl", lib), ("models.nsl", models), ("main.nsl", main)];
    assert_eq!(run(&files), expected);
    // The library the copies are in asks for the program's own models.
    succeeds(&files, &["build", "--shared-lib", "main.nsl", "-o", "out.so"]);
}

/// A program of one module takes the other frontend. `quiet` keeps its
/// `@no_grad` in its copy, under either way of building the backward pass.
#[test]
fn a_program_of_one_module_gets_its_copies() {
    let main = "\
model Scale(k: float):
    w: Tensor = full([2], k)

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

    fn count(self) -> int:
        return 2

fn size(m) -> int:
    return m.count()

fn loud(m, x: Tensor) -> Tensor:
    return m.forward(x)

@no_grad
fn quiet(m, x: Tensor) -> Tensor:
    return m.forward(x)

let s = Scale(3.0)
let t = Scale(5.0)
print(size(t) + size(s))
let w = full([2], 2.0)
let (a, ga) = grad(w):
    sum(loud(s, w) * w)
print(ga)
let (b, gb) = grad(w):
    sum(quiet(s, w) * w)
print(gb)
";
    let expected = "4\ntensor([12.0, 12.0])\ntensor([6.0, 6.0])\n";
    for args in [&["run", "main.nsl"][..], &["run", "--source-ad", "main.nsl"][..]] {
        assert_eq!(succeeds(&[("main.nsl", main)], args), expected, "{args:?}");
    }
    succeeds(&[("main.nsl", main)], &["check", "main.nsl"]);
}

/// Three SGD steps on `sum((w - 3)^2)`, the loss computed by a copy in another
/// module: w goes 1, 2, 2.5, 2.75.
#[test]
fn training_through_a_copy_gives_the_same_weights() {
    let lib = "\
fn loss_of(net, x: Tensor) -> Tensor:
    let d = net.forward(x) - 3.0
    return sum(d * d)
";
    let main = "\
from lib import loss_of

model Tiny:
    w: Tensor = full([2], 1.0)

    fn forward(self, x: Tensor) -> Tensor:
        return self.w * x

let m = Tiny()
train(model = m, epochs = 3):
    optimizer: SGD(lr = 0.25)
    step(batch):
        let loss = loss_of(m, ones([2]))
print(m.w)
";
    for args in [&["run", "main.nsl"][..], &["run", "--source-ad", "main.nsl"][..]] {
        let out = succeeds(&[("lib.nsl", lib), ("main.nsl", main)], args);
        assert!(out.ends_with("tensor([2.75, 2.75])\n"), "{args:?}: {out}");
    }
}

/// A copy compiled away from its model must release no tensor the model still
/// holds. Each `forward` hands back or keeps one in a different way, and the
/// values must be those of the same function written for the model's class.
#[test]
fn a_copy_frees_only_what_it_may() {
    let lib = "\
fn drive(m, x: Tensor, n: int) -> Tensor:
    let total = x * 0.0
    let cur = x
    for _ in 0..n:
        let out = m.forward(cur)
        let again = m.forward(cur)
        total = total + out + again + cur
        cur = out * 1.0 + 1.0
        let filler = full([4], 77.0) * 3.0
        total = total + filler * 0.0
    let last = m.forward(cur)
    return total + last + cur + x
";
    let forwards = [
        ("", "return self.w"),
        ("", "let r = self.cache + x * 2.0\n        self.cache = x\n        return r"),
        ("", "return x"),
        ("", "return pick(self, x)"),
        // A function of the program that has a builtin's name.
        ("fn relu(t: Tensor) -> Tensor:\n    return t\n", "return relu(x)"),
        ("", "return x.reshape([4])"),
    ];
    for (before, body) in forwards {
        let model = format!(
            "{before}
model M:
    w: Tensor = full([4], 3.0)
    cache: Tensor = full([4], 0.5)

    fn forward(self, x: Tensor) -> Tensor:
        {body}

fn pick(m: M, x: Tensor) -> Tensor:
    return m.w
"
        );
        let tail = "\
let m = M()
let x = full([4], 2.0)
for _ in 0..3:
    print(drive(m, x, 20))
print(x)
print(m.w)
print(m.cache)
";
        let generic = format!("from lib import drive\n{model}{tail}");
        let typed = format!("{model}{}{tail}", lib.replace("drive(m,", "drive(m: M,"));
        let expected = run(&[("main.nsl", &typed)]);
        assert_eq!(expected.len(), 6, "{body}: {expected:?}");
        assert_eq!(run(&[("lib.nsl", lib), ("main.nsl", &generic)]), expected, "{body}");
    }
}

#[test]
fn an_error_in_a_copy_names_the_function_and_the_model() {
    let lib = "fn apply_to(m, x: Tensor) -> int:\n    return m.forward(x)\n";
    let main = "\
from lib import apply_to
model Same:
    fn forward(self, x: Tensor) -> Tensor:
        return x
print(apply_to(Same(), ones([2])))
";
    let out = nsl(&[("lib.nsl", lib), ("main.nsl", main)], &["run", "main.nsl"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{stderr}");
    assert!(stderr.contains("return type mismatch: expected int"), "{stderr}");
    assert!(
        stderr.contains("`apply_to` has a parameter without a type, and was compiled for the model `Same`"),
        "{stderr}"
    );
}

/// Each module that constructs an imported struct had exported its own copy of
/// the constructor, which did not link.
#[test]
fn an_imported_module_can_construct_an_imported_struct() {
    let shapes = "struct P:\n    a: int\n";
    let user = "from shapes import P\nfn made() -> int:\n    let p = P(a=3)\n    return p.a\n";
    let main = "from user import made\nfrom shapes import P\nprint(made())\nprint(P(a=4).a)\n";
    let files = [("shapes.nsl", shapes), ("user.nsl", user), ("main.nsl", main)];
    assert_eq!(run(&files), ["3", "4"]);
}

/// Where the module binds a function's name to something else, or defines it
/// twice, a call of that name need not mean the function, so it gets no copy.
/// `run(M(), x)` after `let run = other` once ran a copy of the first `run`
/// and printed 2.0, where `other` gives 200.0.
#[test]
fn a_name_that_means_something_else_gets_no_copy() {
    let head = "\
model M:
    fn forward(self, x: Tensor) -> Tensor:
        return x * 2.0

fn run(m, x: Tensor) -> Tensor:
    return m.forward(x)

fn other(m: M, x: Tensor) -> Tensor:
    return m.forward(x) * 100.0
";
    let call = "print(run(M(), ones([1])))\n";
    for rebind in ["let run = other", "let (run, k) = (other, 1)", "fn run(m, x: Tensor) -> Tensor:\n    return x"] {
        let main = format!("{head}\n{rebind}\n{call}");
        let out = nsl(&[("main.nsl", &main)], &["run", "main.nsl"]);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(!out.status.success() && stdout.is_empty(), "{rebind}: {stdout}");
    }
}

/// A method only a tensor has, on a path a model does not take, leaves the
/// function as it was: a copy for the model would refuse `v.sum()`.
#[test]
fn a_tensor_method_on_a_branch_no_model_takes_stays_as_it_was() {
    let main = "\
model M:
    fn forward(self, x: Tensor) -> Tensor:
        return x

fn show(v, is_model: bool):
    if is_model:
        print(\"a model\")
    else:
        print(v.sum())

fn relay(v, is_model: bool):
    show(v, is_model)

show(M(), true)
relay(M(), true)
relay(full([3], 1.0), false)
";
    assert_eq!(run(&[("main.nsl", main)]), ["a model", "a model", "3.0"]);
}
