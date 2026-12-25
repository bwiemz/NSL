//! `--source-ad` compiles a `grad` or `train` block from its text. Wherever
//! the text means something else at run time than the graph built from it,
//! the gradient used to be wrong with no error:
//!
//! * the weight read through another name (`let v = w` outside the block, a
//!   struct field, a tied weight) was a constant;
//! * `xs[0]` on a list or tuple computed with the tensor's address;
//! * a local or a `const` took the value of an outer variable of its name;
//! * a closure named like a builtin ran the builtin;
//! * a rebinding of an outer name, a tuple unpacking and a `match` were not
//!   in the graph at all;
//! * a number chosen by a run-time `if` became a tensor, whose address a
//!   shape then took.
//!
//! Each block is now either compiled right or handed to the tape with a
//! warning. The values below are worked out by hand.

use std::path::PathBuf;
use std::process::Command;

use assert_cmd::prelude::*;

const FELL_BACK: &str = "falling back to tape-based AD";

fn workspace_root() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

struct Run {
    ok: bool,
    numbers: Vec<f64>,
    stderr: String,
}

fn run(source: &str, source_ad: bool) -> Run {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("prog.nsl");
    std::fs::write(&file, source).unwrap();
    let mut command = Command::cargo_bin("nsl").unwrap();
    command
        .env("NSL_STDLIB_PATH", workspace_root().join("stdlib"))
        .current_dir(dir.path())
        .arg("run")
        .arg(&file)
        .args(["--target", "cpu"]);
    if source_ad {
        command.arg("--source-ad");
    }
    let out = command.output().unwrap();
    let numbers = String::from_utf8_lossy(&out.stdout)
        .split(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | 'e' | 'E' | '+')))
        .filter_map(|token| token.parse::<f64>().ok())
        .collect();
    Run { ok: out.status.success(), numbers, stderr: String::from_utf8_lossy(&out.stderr).into_owned() }
}

fn assert_close(got: &[f64], want: &[f64], what: &str, stderr: &str) {
    assert!(
        got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g - w).abs() < 2e-5),
        "{what}: printed {got:?}, expected {want:?}\n{stderr}"
    );
}

/// Source AD compiles every block of `source` and prints `want`.
fn compiled(source: &str, want: &[f64]) {
    let got = run(source, true);
    assert!(got.ok, "run failed:\n{}", got.stderr);
    assert!(!got.stderr.contains(FELL_BACK), "fell back to the tape:\n{}", got.stderr);
    assert_close(&got.numbers, want, "--source-ad", &got.stderr);
}

/// Source AD hands every one of the `blocks` blocks of `source` to the tape,
/// and prints `want`.
fn refused(source: &str, blocks: usize, want: &[f64]) {
    let got = run(source, true);
    assert!(got.ok, "run failed:\n{}", got.stderr);
    assert_eq!(got.stderr.matches(FELL_BACK).count(), blocks, "fallbacks:\n{}", got.stderr);
    assert_close(&got.numbers, want, "--source-ad", &got.stderr);
}

/// `base` is `[1, 2, 3, 4]`; each gradient of `sum(base * <alias of base>)`
/// is `2 * base`.
#[test]
fn a_weight_read_through_another_name_keeps_its_gradient() {
    compiled(
        r#"
struct Box:
    t: Tensor
fn same(t: Tensor) -> Tensor:
    return t
let base = arange(1.0, 5.0)
let half = full([4], 0.5)
let outer = base
let returned = same(base)
let boxed = Box(t=base)
let (l1, g1) = grad(base):
    sum(base * outer)
print(g1)
let (l2, g2) = grad(base):
    sum(base * returned)
print(g2)
let (l3, g3) = grad(base):
    sum(base * boxed.t)
print(g3)
let (l4, g4) = grad(base):
    let inner = base
    sum(base * inner)
print(g4)
let (l5, g5) = grad(base):
    sum(base * half)
print(g5)
"#,
        &[2., 4., 6., 8., 2., 4., 6., 8., 2., 4., 6., 8., 2., 4., 6., 8., 0.5, 0.5, 0.5, 0.5],
    );
}

#[test]
fn a_tied_weight_is_one_tensor() {
    compiled(
        r#"
model Lin:
    w: Tensor = arange(1.0, 5.0)
    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w
model Two:
    a: Lin = Lin()
    b: Lin = Lin()
    fn forward(self, x: Tensor) -> Tensor:
        return self.b.forward(self.a.forward(x))
let m = Two()
m.b = m.a
let x = full([4], 2.0)
let (l, g) = grad(m.a.w):
    sum(m.forward(x))
print(l)
print(g)
"#,
        &[60., 4., 8., 12., 16.],
    );
}

#[test]
fn numbers_from_outside_the_block_are_numbers() {
    compiled(
        r#"
struct Cfg:
    scale: float
let base = arange(1.0, 5.0)
let k = 2.5
let n = 3
let cfg = Cfg(scale=1.5)
let (l1, g1) = grad(base):
    sum(base * k)
print(g1)
let (l2, g2) = grad(base):
    sum(base * n)
print(g2)
let (l3, g3) = grad(base):
    sum(base * cfg.scale)
print(g3)
let (l4, g4) = grad(base):
    let s = base.reshape([2, 2]).shape
    sum(base * s[-1])
print(g4)
"#,
        &[2.5, 2.5, 2.5, 2.5, 3., 3., 3., 3., 1.5, 1.5, 1.5, 1.5, 2., 2., 2., 2.],
    );
}

#[test]
fn the_loss_is_the_last_expression_and_a_fixed_if_takes_one_branch() {
    compiled(
        r#"
fn f(x: Tensor) -> Tensor:
    let y = sum(x * x)
    let unused = x * 2.0
    return y
let base = arange(1.0, 5.0)
let (l1, g1) = grad(base):
    f(base)
print(l1)
print(g1)
let (l2, g2) = grad(base):
    let y = base * 1.0
    if 1 > 0:
        y = base * 3.0
    sum(y)
print(l2)
print(g2)
"#,
        &[30., 2., 4., 6., 8., 30., 3., 3., 3., 3.],
    );
}

#[test]
fn a_method_does_not_see_its_callers_locals() {
    compiled(
        r#"
const K = 3.0
model M:
    w: Tensor = arange(1.0, 5.0)
    fn inner(self, x: Tensor) -> Tensor:
        return x * K
    fn outer(self, x: Tensor) -> Tensor:
        let K = 100.0
        return self.inner(x * self.w)
let m = M()
let x = full([4], 2.0)
let (l, g) = grad(m.w):
    sum(m.outer(x))
print(l)
print(g)
"#,
        &[60., 6., 6., 6., 6.],
    );
}

/// A list, a tuple, a closure named like a builtin, an unpacking and a
/// `match`.
#[test]
fn values_the_graph_cannot_hold_go_to_the_tape() {
    refused(
        r#"
let base = arange(1.0, 5.0)
let half = full([4], 0.5)
let held = [half, base]
let pair = (half, base)
let exp = |t: Tensor| t * 100.0
let (l1, g1) = grad(base):
    sum(base * held[0])
print(g1)
let (l2, g2) = grad(base):
    sum(base * pair[0])
print(g2)
let (l3, g3) = grad(base):
    sum(exp(base))
print(g3)
let (l4, g4) = grad(base):
    let (a, b) = pair
    sum(base * a)
print(g4)
let (l5, g5) = grad(base):
    let y = base * 1.0
    match 1:
        case 1:
            y = base * 5.0
        case _:
            y = base * 7.0
    sum(y)
print(g5)
"#,
        5,
        &[
            0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 100., 100., 100., 100., 0.5, 0.5, 0.5, 0.5, 5.,
            5., 5., 5.,
        ],
    );
}

/// A local of an outer variable's name, an assignment to an outer variable
/// and a condition read at run time.
#[test]
fn rebinding_and_run_time_conditions_go_to_the_tape() {
    refused(
        r#"
let base = arange(1.0, 5.0)
let other = full([4], 0.5)
let k = 5.0
let n = 3
let (l1, g1) = grad(base):
    let k = 2.0
    sum(base * k)
print(g1)
let (l2, g2) = grad(base):
    other = base * 2.0
    sum(other * base)
print(g2)
print(other)
let (l3, g3) = grad(base):
    let y = base * 1.0
    if n > 2:
        y = base * 3.0
    sum(y)
print(g3)
"#,
        3,
        &[2., 2., 2., 2., 4., 8., 12., 16., 2., 4., 6., 8., 3., 3., 3., 3.],
    );
}

/// A dropout flag chosen at run time (the graph's dropout always trains),
/// and a whole number where the lowering reads a float.
#[test]
fn a_run_time_dropout_flag_and_a_whole_eps_go_to_the_tape() {
    let program = r#"
let base = arange(1.0, 5.0)
let one = 1
let (l1, g1) = grad(base):
    sum(dropout(base, 0.5, one > 2) * 2.0)
print(g1)
let (l2, g2) = grad(base):
    sum(rmsnorm(base, ones([4]), one) * base)
print(g2)
"#;
    let (tape, source) = both(program);
    assert!(source.ok, "run failed:\n{}", source.stderr);
    assert_close(&source.numbers[..4], &[2., 2., 2., 2.], "dropout off", &source.stderr);
    assert_close(&source.numbers, &tape.numbers, "--source-ad", &source.stderr);
    assert_eq!(source.stderr.matches(FELL_BACK).count(), 2, "fallbacks:\n{}", source.stderr);
}

/// A `for`, a `match` and a parameter bind a name without codegen recording
/// its type, so what it has on record is an earlier binding's, or nothing. A
/// block that read a tensor as an `int` printed its address, and one that read
/// an `int` as a tensor stopped on an invalid handle.
#[test]
fn a_name_bound_again_is_read_as_what_it_now_holds() {
    let program = r#"
fn scaled(x: Tensor, s: int) -> Tensor:
    let (l, g) = grad(x):
        sum(x * s)
    return g
let base = arange(1.0, 5.0)
print(scaled(base, 9))
let k = 2
print(k)
for k in [full([4], 3.0)]:
    let (l, g) = grad(base):
        sum(base * k)
    print(g)
let n = full([4], 2.0)
for n in range(2, 4):
    let (l, g) = grad(base):
        sum(base * n)
    print(g)
let t = full([4], 7.0)
let j = 3
print(j)
match t:
    case j:
        let (l, g) = grad(base):
            sum(base * j)
        print(g)
match 5:
    case q:
        let (l, g) = grad(base):
            sum(base * q)
        print(g)
for (a, b) in [(2, 3.0)]:
    let (l, g) = grad(base):
        sum(base * a * b)
    print(g)
for r in [6]:
    let (l, g) = grad(base):
        sum(base * r)
    print(g)
"#;
    let (tape, source) = both(program);
    assert!(source.ok, "run failed:\n{}", source.stderr);
    assert!(!source.stderr.contains(FELL_BACK), "fell back:\n{}", source.stderr);
    assert_close(&source.numbers, &tape.numbers, "--source-ad", &source.stderr);
}

/// A value exactly at a bound of `clamp` has no gradient on the tape.
#[test]
fn a_value_at_a_clamp_bound_has_no_gradient() {
    let program = r#"
let x = arange(0.0, 4.0) * 0.5
let (l, g) = grad(x):
    sum(clamp(x, 0.0, 1.0))
print(g)
"#;
    compiled(program, &[0., 1., 0., 0.]);
}

/// A bound of `clamp` and a scale of attention may be written as whole
/// numbers. The first fell back to the tape; the second stopped the backward
/// pass on an invalid tensor handle.
#[test]
fn whole_numbers_where_a_call_fixes_a_number() {
    let program = r#"
let x = arange(0.0, 6.0) * 0.5 - 1.0
let (l, g) = grad(x):
    sum(clamp(x, 0, 1) * x)
print(g)
let q = (arange(0.0, 24.0) * 0.07 - 0.5).reshape([1, 2, 3, 4])
let w = (arange(0.0, 24.0) * 0.01).reshape([1, 2, 3, 4])
let (l2, g2) = grad(q):
    sum(scaled_dot_product_attention(q, q, q, 2) * w)
print(g2)
"#;
    let (tape, source) = both(program);
    assert!(source.ok, "run failed:\n{}", source.stderr);
    assert!(!source.stderr.contains(FELL_BACK), "fell back:\n{}", source.stderr);
    assert_close(&source.numbers, &tape.numbers, "--source-ad", &source.stderr);
}

const MODEL: &str = r#"
model M:
    w: Tensor = arange(1.0, 5.0) * 0.1
    u: Tensor = full([4], 0.5)
    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w + self.u
let m = M()
let x = arange(1.0, 5.0)
let y = full([4], 2.0)
"#;

fn train_program(before: &str, step: &str, after: &str) -> String {
    format!(
        "{MODEL}{before}\ntrain(model = m, epochs = 2):\n    optimizer: SGD(lr = 0.01)\n    \
         step(batch):\n{step}        let d = p - y\n        let loss = sum(d * d)\n\
         print(m.w)\nprint(m.u)\n{after}"
    )
}

/// Runs `program` both ways and returns the two runs.
fn both(program: &str) -> (Run, Run) {
    let tape = run(program, false);
    assert!(tape.ok, "tape run failed:\n{}", tape.stderr);
    (tape, run(program, true))
}

#[test]
fn a_train_step_matches_the_tape() {
    let cases = [
        // One tensor under two names: stepped once, not once per name.
        ("tied weights", train_program("m.u = m.w", "        let p = m.forward(x)\n", "")),
        (
            "a captured float",
            train_program("let k = 2.0", "        let p = m.forward(x) * k\n", ""),
        ),
        (
            "a step local of a field's name",
            train_program(
                "",
                "        let w = full([4], 3.0)\n        let p = m.forward(x) + x * w\n",
                "",
            ),
        ),
    ];
    for (what, program) in cases {
        let (tape, source) = both(&program);
        assert!(source.ok, "{what}: run failed:\n{}", source.stderr);
        assert!(!source.stderr.contains(FELL_BACK), "{what}: fell back:\n{}", source.stderr);
        assert_close(&source.numbers, &tape.numbers, what, &source.stderr);
    }
}

/// `s` is chosen at run time. A tensor op makes the choice, so `s` may be
/// scaled by, but the shape `[s]` would take that tensor's address.
#[test]
fn a_number_chosen_at_run_time_is_not_a_shape() {
    let step = |use_of_s: &str| {
        train_program(
            "",
            &format!(
                "        let s = 2\n        if x.ndim > 0:\n            s = 3\n        \
                 let p = m.forward(x) * {use_of_s}\n"
            ),
            "",
        )
    };
    let (tape, source) = both(&step("s"));
    assert!(source.ok && !source.stderr.contains(FELL_BACK), "{}", source.stderr);
    assert_close(&source.numbers, &tape.numbers, "scaled by s", &source.stderr);

    let (tape, source) = both(&step("sum(full([s], 1.0))"));
    assert!(source.ok && source.stderr.contains(FELL_BACK), "{}", source.stderr);
    assert_close(&source.numbers, &tape.numbers, "s as a shape", &source.stderr);

    // A float literal has no type on the tape, and is a number all the same.
    compiled(
        r#"
let x = arange(1.0, 5.0)
let (l, g) = grad(x):
    let s = 2.0
    if x.ndim > 0:
        s = 3.0
    sum(x * s)
print(g)
"#,
        &[3., 3., 3., 3.],
    );
}

/// A dict in a dict is still read by its keys.
#[test]
fn a_nested_dict_read_compiles() {
    compiled(
        r#"
let d = {"o": {"k": arange(1.0, 5.0)}}
let x = ones([4])
let (l, g) = grad(x):
    sum(x * d.o.k)
print(g)
"#,
        &[1., 2., 3., 4.],
    );
}

/// The second backward for an aliased weight cannot lower a fused loss, whose
/// backward takes what its forward saved. A step with one and a float tensor
/// from outside must still build (the kernel itself needs a GPU to run).
#[test]
fn a_fused_loss_step_with_an_outer_tensor_builds() {
    let program = r#"from nsl.nn.losses import cross_entropy

model M:
    embed: Tensor = randn([128, 64]) * 0.1
    lm_bias: Tensor = zeros([128])

    fn forward(self, input_ids: Tensor, shift: Tensor) -> Tensor:
        let flat_ids = input_ids.reshape([128])
        let h = embedding_lookup(self.embed, flat_ids) + shift
        return (h @ self.embed.transpose(0, 1)) + self.lm_bias

let m = M()
let tokens = arange(256)
let loader = DataLoader(tokens, batch_size=2, seq_len=64, shuffle=false, drop_last=true)
let shift = ones([128, 64]) * 0.01

@fused_lm_ce(enabled=true, dtype="f32", vocab_size=128, hidden_size=64, batch_size=2, seq_len=64, vocab_tile=128)
train(model=m, epochs=1):
    optimizer: AdamW(lr=0.002)
    step(batch):
        let logits = m.forward(batch.input_ids, shift)
        let loss = cross_entropy(logits, batch.labels.reshape([128]))
"#;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("prog.nsl");
    std::fs::write(&file, program).unwrap();
    let out = Command::cargo_bin("nsl")
        .unwrap()
        .env("NSL_STDLIB_PATH", workspace_root().join("stdlib"))
        .current_dir(dir.path())
        .arg("build")
        .arg(&file)
        .args(["--source-ad", "--emit-obj", "-o", "prog.o"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert!(!stderr.contains(FELL_BACK), "{stderr}");
}

/// `grad_accumulation` with AdamW takes the deferred window, which adds each
/// gradient into a buffer chosen by the weight's name.
#[test]
fn a_tied_weight_has_one_accumulation_buffer() {
    let program = format!(
        "{MODEL}m.u = m.w\ntrain(model = m, epochs = 4, grad_accumulation = 2):\n    \
         optimizer: AdamW(lr = 0.1)\n    step(batch):\n        \
         let p = m.forward(x) + x * x * m.u\n        let d = p - y\n        \
         let loss = sum(d * d)\nprint(m.w)\n"
    );
    let (tape, source) = both(&program);
    assert!(source.ok, "run failed:\n{}", source.stderr);
    assert!(!source.stderr.contains(FELL_BACK), "fell back:\n{}", source.stderr);
    assert_close(&source.numbers, &tape.numbers, "tied weights, accumulated", &source.stderr);
}

#[test]
fn a_train_step_that_updates_an_outer_variable_goes_to_the_tape() {
    let program = train_program(
        "let steps = 0",
        "        steps = steps + 1\n        let p = m.forward(x)\n",
        "print(steps)\n",
    );
    let (tape, source) = both(&program);
    assert!(source.ok, "run failed:\n{}", source.stderr);
    assert!(source.stderr.contains(FELL_BACK), "did not fall back:\n{}", source.stderr);
    assert_close(&source.numbers, &tape.numbers, "outer counter", &source.stderr);
}

/// A train step that reads a weight under a name bound outside it: the tape
/// differentiates that read too. Only the run can tell that the two names are
/// one tensor.
#[test]
fn a_weight_read_under_an_outer_name_in_a_train_step_keeps_its_gradient() {
    let step = "        let p = m.forward(x) + x * w2\n";
    let windowed = |optimizer: &str| {
        format!(
            "{MODEL}let w2 = m.w\ntrain(model = m, epochs = 4, grad_accumulation = 2, grad_clip = 0.5):\n    \
             optimizer: {optimizer}\n    step(batch):\n{step}        let d = p - y\n        \
             let loss = sum(d * d)\nprint(m.w)\nprint(m.u)\n"
        )
    };
    let cases = [
        ("a field bound to a variable", train_program("let w2 = m.w", step, "")),
        ("through a list", train_program("let l = [m.w]\nlet w2 = l[0]", step, "")),
        ("SGD, accumulated and clipped", windowed("SGD(lr = 0.01)")),
        ("AdamW, accumulated and clipped", windowed("AdamW(lr = 0.1)")),
        // Not an alias: the run finds nothing to add.
        ("a fresh tensor", train_program("let w2 = arange(1.0, 5.0) * 0.1", step, "")),
    ];
    for (what, program) in cases {
        let (tape, source) = both(&program);
        assert!(source.ok, "{what}: run failed:\n{}", source.stderr);
        assert!(!source.stderr.contains(FELL_BACK), "{what}: fell back:\n{}", source.stderr);
        assert_close(&source.numbers, &tape.numbers, what, &source.stderr);
    }
}

/// `m.u = m.w` with `u` frozen: the tape trains the tensor on its whole
/// gradient, the reads through `u` included.
#[test]
fn a_frozen_name_for_a_trained_tensor_keeps_its_gradient() {
    let program = train_program("m.u = m.w", "        let p = m.forward(x)\n", "")
        .replace("let m = M()", "@freeze(include=[\"u\"])\nlet m = M()");
    let (tape, source) = both(&program);
    assert!(source.ok, "run failed:\n{}", source.stderr);
    assert!(!source.stderr.contains(FELL_BACK), "fell back:\n{}", source.stderr);
    assert_close(&source.numbers, &tape.numbers, "frozen alias", &source.stderr);
}

/// A step body left to the tape still accumulates: the hook that would have
/// filled the window's buffers is not there to do it.
#[test]
fn a_train_step_left_to_the_tape_trains_under_accumulation() {
    let step = "        let p = m.forward(x)\n        match 1:\n            case 1:\n                \
                p = p * 1.0\n            case _:\n                p = p * 2.0\n        \
                let d = p - y\n        let loss = sum(d * d)\n";
    for optimizer in ["SGD(lr = 0.01)", "Adam(lr = 0.1)", "AdamW(lr = 0.1)"] {
        let program = format!(
            "{MODEL}train(model = m, epochs = 4, grad_accumulation = 2, grad_clip = 1.0):\n    \
             optimizer: {optimizer}\n    step(batch):\n{step}print(m.w)\nprint(m.u)\n"
        );
        let (tape, source) = both(&program);
        assert!(source.ok, "{optimizer}: run failed:\n{}", source.stderr);
        assert!(source.stderr.contains(FELL_BACK), "{optimizer}: did not fall back");
        assert_close(&source.numbers, &tape.numbers, optimizer, &source.stderr);
        assert!((source.numbers[0] - 0.1).abs() > 1e-3, "{optimizer}: w did not move");
    }
}

/// A loop over a model's layers may name its variable after another model,
/// which the name means again after the loop.
#[test]
fn a_loop_variable_named_like_a_model_does_not_outlive_the_loop() {
    compiled(
        r#"
model B:
    w: Tensor = full([4], 2.0)
    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w
model N:
    w: Tensor = full([4], 5.0)
    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w * self.w
model M:
    blocks: [B; 2] = [B(), B()]
    fn forward(self, x: Tensor) -> Tensor:
        let h = x * 1.0
        for n in self.blocks:
            h = n.forward(h)
        return h
let m = M()
let n = N()
let x = arange(1.0, 5.0)
let (l, g) = grad(x):
    sum(n.forward(m.forward(x)))
print(l)
print(g)
"#,
        &[1000., 100., 100., 100., 100.],
    );
}
