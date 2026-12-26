//! A `train` or `distill` block inside a function, loop, `if` or `match`
//! failed to compile: the optimizer was only imported for a block at the top
//! level, and a model reached through a parameter or a loop variable had no
//! layout. `return`, `break` and `continue` cannot jump out of one, because
//! the block takes its optimizer down only after the last epoch.

use std::process::{Command, Output};

const MODEL: &str = "\
model Tiny:
    w: Tensor = ones([2])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

let m = Tiny()
";

fn run(source: &str, args: &[&str]) -> Output {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = tempfile::tempdir().unwrap();
    let prog = dir.path().join("main.nsl");
    std::fs::write(&prog, format!("{MODEL}{source}")).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .arg(&prog)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .current_dir(dir.path())
        .output()
        .expect("spawn nsl")
}

fn assert_prints(source: &str, args: &[&str], expected: &str) {
    let out = run(source, args);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{source}\n{stderr}");
    let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    assert_eq!(stdout, expected, "{source}\n{stderr}");
}

/// SGD on `sum(x * w)` with `lr = 0.25` and `x = ones([2])` takes 0.25 off
/// each weight at every step, starting from 1.
fn train(indent: usize, model: &str, epochs: u32) -> String {
    let pad = " ".repeat(indent);
    format!(
        "{pad}train(model = {model}, epochs = {epochs}):
{pad}    optimizer: SGD(lr = 0.25)
{pad}    step(batch):
{pad}        let loss = sum({model}.forward(ones([2])))
"
    )
}

#[test]
fn a_train_block_runs_inside_a_function_with_a_model_parameter() {
    let source = format!(
        "fn fit(net: Tiny):\n{}fit(m)\nprint(m.w.sum().item())\n",
        train(4, "net", 2)
    );
    for args in [&["run"][..], &["run", "--source-ad"][..]] {
        assert_prints(&source, args, "1\n");
    }
}

#[test]
fn a_train_block_runs_in_loops_and_branches() {
    let source = format!(
        "for i in range(2):\n{}print(m.w.sum().item())
if m.w.sum().item() > 0.0:\n{}let j = 0
while j < 1:\n{}    j = j + 1
match j:
    case 1:\n{}    case _:
        print(9)
print(m.w.sum().item())
for net in [Tiny(), Tiny()]:\n{}    print(net.w.sum().item())
",
        train(4, "m", 1),
        train(4, "m", 1),
        train(4, "m", 1),
        train(8, "m", 1),
        train(4, "net", 2),
    );
    assert_prints(&source, &["run"], "1\n-0.5\n1\n1\n");
}

/// Two batches of four rows per call, each taking 1 off both weights.
#[test]
fn a_loader_made_in_a_function_or_before_a_loop_feeds_each_training() {
    let step = "        optimizer: SGD(lr = 0.25)
        step(batch):
            let loss = sum(net.forward(batch.x))
";
    let source = format!(
        "fn fit(net: Tiny, x: Tensor, y: Tensor):
    let loader = TensorLoader(x, y, batch_size=4)
    train(model = net, epochs = 1):
        data:
            let batches = loader
{step}
for i in range(2):
    fit(m, ones([8, 2]), zeros([8, 2]))
    print(m.w.sum().item())
let net = Tiny()
let shared = TensorLoader(ones([8, 2]), zeros([8, 2]), batch_size=4)
for i in range(2):
    train(model = net, epochs = 1):
        data:
            let batches = shared
{step}    print(net.w.sum().item())
"
    );
    assert_prints(&source, &["run"], "-2\n-6\n-2\n-6\n");
}

#[test]
fn a_distill_block_runs_inside_a_function() {
    let source = "fn fit(teacher: Tiny, student: Tiny):
    distill(teacher = teacher, student = student, epochs = 2):
        optimizer: SGD(lr = 0.25)
        step(batch):
            let loss = sum(student.forward(ones([2])))
let teacher = Tiny()
fit(teacher, m)
print(m.w.sum().item())
print(teacher.w.sum().item())
";
    assert_prints(source, &["run", "--source-ad"], "1\n2\n");
}

/// Only the entry file had its optimizer imported, so a function of another
/// module could not train.
#[test]
fn a_function_of_an_imported_module_can_train() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = tempfile::tempdir().unwrap();
    let library = format!(
        "{}\nfn fit(net: Tiny):\n{}",
        MODEL.trim_end_matches("let m = Tiny()\n"),
        train(4, "net", 2)
    );
    std::fs::write(dir.path().join("lib.nsl"), library).unwrap();
    std::fs::write(
        dir.path().join("main.nsl"),
        "from lib import {Tiny, fit}\nlet m = Tiny()\nfit(m)\nprint(m.w.sum().item())\n",
    )
    .unwrap();
    for flags in [&[][..], &["--source-ad"][..]] {
        let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
            .arg("run")
            .args(flags)
            .arg("main.nsl")
            .env("NSL_STDLIB_PATH", root.join("stdlib"))
            .current_dir(dir.path())
            .output()
            .expect("spawn nsl");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{flags:?}\n{stderr}");
        let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
        assert_eq!(stdout, "1\n", "{flags:?}\n{stderr}");
    }
}

/// `pred` only borrows the model's weights until a step rebinds it, and the
/// block may not run at all. Neither way may release the weights.
#[test]
fn a_skipped_or_repeated_block_leaves_a_borrowed_name_alone() {
    let block = "        train(model = net, epochs = 2):
            optimizer: SGD(lr = 0.25)
            step(batch):
                let pred = net.forward(ones([2]))
                let loss = sum(pred)
    print(pred.sum().item())
";
    for (header, skip, once) in [("if n > 0:", "0", "1"), ("for i in range(n):", "0", "1")] {
        let source = format!(
            "fn fit(net: Tiny, n: int):
    let pred = net.w
    {header}
{block}
fit(m, {skip})
let other = [full([2], 7.0), full([2], 8.0)]
print(m.w.sum().item())
fit(m, {once})
fit(m, {skip})
print(m.w.sum().item())
"
        );
        assert_prints(&source, &["run"], "2\n2\n1.5\n1\n1\n");
    }
}

#[test]
fn jumping_out_of_a_train_block_is_refused() {
    let block = |statement: &str, callback: &str| {
        format!(
            "    train(model = m, epochs = 2):
        optimizer: SGD(lr = 0.25)
        step(batch):
            let loss = sum(m.forward(ones([2])))
            {statement}
        callbacks:
            on_epoch(epoch, loss):
                {callback}
"
        )
    };
    for (keyword, source) in [
        ("return", format!("fn fit(m: Tiny):\n{}", block("return", "print(epoch)"))),
        ("return", format!("fn fit(m: Tiny):\n{}", block("print(1)", "return"))),
        ("break", format!("for i in range(2):\n{}", block("break", "print(epoch)"))),
        ("continue", format!("for i in range(2):\n{}", block("print(1)", "continue"))),
    ] {
        let out = run(&source, &["check"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{source}");
        let expected = format!("`{keyword}` cannot leave a train block");
        assert!(stderr.contains(&expected), "{source}\n{stderr}");
    }
    let inner = block("for k in range(3):\n                break", "print(epoch)");
    let out = run(&format!("for i in range(1):\n{inner}"), &["run"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

/// Under tape AD a step's recording replaced the one around it, so a function
/// that trains, called from a `grad` block, made that block's gradient zero.
#[test]
fn training_while_a_grad_block_records_stops_the_program() {
    let fit = format!("fn fit(net: Tiny):\n{}", train(4, "net", 1));
    for body in ["fit(m)".to_string(), train(4, "m", 1).trim_start().to_string()] {
        let source = format!(
            "{fit}let w = full([2], 3.0)
let (l, g) = grad(w):
    let a = w * 2.0
    {body}
    sum(a * w)
print(g)
"
        );
        let out = run(&source, &["run"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{source}\n{}", String::from_utf8_lossy(&out.stdout));
        assert!(
            stderr.contains("a train block cannot run while a `grad` block"),
            "{source}\n{stderr}"
        );
    }
}

/// `def fit(model, ...)` as Python writes it: the block needs the class, so
/// say which parameter to annotate.
#[test]
fn an_unannotated_model_parameter_is_refused_with_the_fix() {
    let train_fit = format!("fn fit(net):\n{}fit(m)\n", train(4, "net", 1));
    let distill_fit = "fn fit(net):
    distill(teacher = m, student = net, epochs = 1):
        optimizer: SGD(lr = 0.25)
        step(batch):
            let loss = sum(net.forward(ones([2])))
fit(m)
";
    for source in [train_fit.as_str(), distill_fit] {
        let out = run(source, &["check"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{source}");
        assert!(
            stderr.contains("cannot train `net`: parameter `net` has no type annotation"),
            "{source}\n{stderr}"
        );
    }
}

/// Jumping out of a `grad` block left the tape recording, which a later train
/// block would now take for a recording it must not replace.
#[test]
fn a_train_block_runs_after_a_grad_block_was_left_early() {
    let grad = |jump: &str| {
        format!(
            "    let (l, g) = grad(v):
        if true:
            {jump}
        sum(v * v)
"
        )
    };
    let source = format!(
        "fn early(v: Tensor) -> int:
{}    return 0
print(early(ones([2])))
let v = ones([2])
for i in range(1):
{}for i in range(2):
{}{}print(m.w.sum().item())
",
        grad("return 1"),
        grad("break"),
        grad("continue"),
        train(0, "m", 1),
    );
    assert_prints(&source, &["run"], "1\n1.5\n");
}
