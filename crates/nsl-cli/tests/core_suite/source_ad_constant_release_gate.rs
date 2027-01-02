//! A train step under `--source-ad` frees the scalar tensors its lowering
//! makes for constants: the 1.0 the backward starts from, and each literal the
//! step computes with. They are in no owned set, and one of each stayed
//! allocated for every step a program ran.
//!
//! Each program runs for a few steps and for many, and must end with as many
//! tensors alive after both. Freed memory is overwritten (`MALLOC_PERTURB_`),
//! and the trained weights must be what the tape gives, so a constant freed
//! while something still reads it shows up too.

use std::collections::HashSet;
use std::path::Path;
use std::process::Command;

/// The tensors still allocated when the program ends, and what it printed.
fn run(source: &str, source_ad: bool) -> (usize, String) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("program.nsl");
    std::fs::write(&program, source).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_nsl"));
    command.arg("run");
    if source_ad {
        command.arg("--source-ad");
    }
    let out = command
        .arg(&program)
        .current_dir(dir.path())
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .env("NSL_DEBUG_MEM_TRACE", "1")
        .env("MALLOC_PERTURB_", "165")
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{:?}\n{log}\nprogram:\n{source}", out.status);
    if source_ad {
        assert!(!log.contains("falling back to tape"), "not lowered by source AD:\n{log}");
    }
    // By address, as some tensors are made without a line.
    let mut alive = HashSet::new();
    let mut made = 0;
    for line in log.lines() {
        let Some((_, event)) = line.split_once("[tensor-trace] ") else { continue };
        let words: Vec<&str> = event.split_whitespace().collect();
        match words[..] {
            ["new", tensor, ..] => {
                made += 1;
                alive.insert(tensor);
            }
            // A view's last reference to its owner goes by `deref-owner`.
            ["free" | "deref-owner", tensor, ..] if words.contains(&"rc_pre=1") => {
                alive.remove(tensor);
            }
            _ => {}
        }
    }
    assert!(made > 0, "nothing was traced:\n{log}");
    (alive.len(), String::from_utf8_lossy(&out.stdout).into_owned())
}

#[track_caller]
fn keeps_nothing(config: &str, optimizer: &str, step: &str) {
    let program = |epochs: usize| {
        format!(
            "model Net:
    w: Tensor = ones([4, 4]) * 0.5
    b: Tensor = zeros([4])

    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w + self.b

let m = Net()
let x = ones([2, 4])

train(model = m, epochs = {epochs}{config}):
    optimizer: {optimizer}
    step(batch):
{step}
print(m.w)
print(m.b)
"
        )
    };
    let (few, _) = run(&program(4), true);
    let (many, trained) = run(&program(24), true);
    assert_eq!(few, many, "tensors alive after 4 steps and after 24, for:\n{step}");
    assert_eq!(trained, run(&program(24), false).1, "source AD and the tape differ for:\n{step}");
}

#[test]
fn the_seed_of_the_backward_is_freed() {
    keeps_nothing("", "SGD(lr = 0.01)", "        let loss = mean(m.forward(x))");
    keeps_nothing("", "SGD(lr = 0.01)", "        let loss = sum(m.forward(x))");
}

#[test]
fn the_literals_of_a_step_are_freed() {
    keeps_nothing("", "SGD(lr = 0.01)", "        let loss = mean(relu(m.forward(x)) * 2.0 - 0.25)");
    // One with a name, read twice and bound again.
    keeps_nothing(
        "",
        "SGD(lr = 0.01)",
        "        let c = 0.5
        let y = m.forward(x) * c
        c = c * 3.0
        let loss = mean(y * y + c) * c",
    );
}

/// Here each gradient is added and freed as the backward makes it.
#[test]
fn constants_are_freed_where_gradients_accumulate() {
    keeps_nothing(
        ", grad_accumulation = 2",
        "AdamW(lr = 0.01)",
        "        let loss = mean(m.forward(x) * 2.0) + sum(m.b)",
    );
}
