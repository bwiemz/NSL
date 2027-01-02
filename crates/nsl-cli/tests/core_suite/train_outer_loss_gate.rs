//! A train step that rebinds a `loss` from outside the block left that name
//! holding the tensor the step had just freed: reading it aborted with
//! "invalid tensor handle", and rebinding it released whatever had taken the
//! freed memory.

use std::process::{Command, Output};

const MODEL: &str = "\
model Tiny:
    w: Tensor = ones([2])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

let m = Tiny()
let x = ones([2])
";

fn run(source: &str, args: &[&str]) -> Output {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = tempfile::tempdir().unwrap();
    let prog = dir.path().join("main.nsl");
    std::fs::write(&prog, format!("{MODEL}{source}")).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .arg("run")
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

/// Three SGD steps on `sum(x * w)` with `lr = 0.25` give losses 2, 1.5, 1.
fn train(step: &str, callbacks: &str) -> String {
    format!(
        "train(model = m, epochs = 3):
    optimizer: SGD(lr = 0.25)
    step(batch):
        {step}
{callbacks}"
    )
}

#[test]
fn an_outer_loss_holds_the_last_loss_after_training() {
    for step in ["let loss = sum(m.forward(x))", "loss = sum(m.forward(x))"] {
        let source = format!(
            "let loss = zeros([1]).sum()\n{}print(loss.item())\nprint(m.w.sum().item())\n",
            train(step, "")
        );
        assert_prints(&source, &[], "1\n0.5\n");
    }
}

/// The freed tensor's memory is taken by the list the callback fills, and was
/// then released again at the next step.
#[test]
fn callbacks_and_a_second_train_block_do_not_release_the_loss_twice() {
    let callbacks = "    callbacks:
        on_step(step, loss):
            kept.append(full([1], 100.0 + float(step)))
        on_epoch(epoch, loss):
            kept.append(full([1], loss.item()))
";
    let block = train("let loss = sum(m.forward(x))", callbacks);
    let source = format!(
        "let loss = zeros([1]).sum()
let kept = [zeros([1])]
{block}{block}print(len(kept))
print(kept[1].item())
print(loss.item() <= 1.0)
"
    );
    // One entry, then three steps and three epochs in each block.
    assert_prints(&source, &[], "13\n101\ntrue\n");
}

#[test]
fn a_loss_that_borrows_a_weight_leaves_the_weight_alone() {
    let source = format!(
        "let loss = m.w\n{}print(loss.item())\nprint(m.w.sum().item())\n",
        train("let loss = sum(m.forward(x))", "")
    );
    assert_prints(&source, &[], "1\n0.5\n");
}

/// After a loop or an `if` at the end of the step, the name holds the same
/// loss under another SSA value, which was taken for a different tensor.
#[test]
fn a_step_that_ends_in_a_loop_or_an_if_keeps_the_outer_loss() {
    for tail in ["for i in range(2):\n            pass", "if m.w.sum().item() > 0.0:\n            pass"] {
        let source = format!(
            "let loss = zeros([1]).sum()\n{}print(loss.item())\nprint(m.w.sum().item())\n",
            train(&format!("let loss = sum(m.forward(x))\n        {tail}"), "")
        );
        assert_prints(&source, &[], "1\n0.5\n");
    }
}
