//! Values that were answered for instead of refused or passed on.
//!
//! * `relu` and `sign` turned a NaN into 0, so a network that had diverged
//!   kept reporting finite losses.
//! * `multinomial` read a negative weight as 0 and drew from logits passed to
//!   it by mistake; an infinite weight drew an arbitrary index.
//! * `argmax(x, dim)` and `topk` rounded an index above 2^24 to a neighbour,
//!   where `x.argmax()` refused.

use std::path::Path;
use std::process::{Command, Output};

fn nsl(args: &[&str], source: &str) -> Output {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("p.nsl");
    std::fs::write(&file, source).unwrap();
    let stdlib = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib");
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .arg(&file)
        .current_dir(dir.path())
        .env("NSL_STDLIB_PATH", stdlib)
        .output()
        .expect("spawn nsl")
}

#[track_caller]
fn prints(args: &[&str], source: &str, expected: &[&str]) {
    let out = nsl(args, source);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{args:?} failed:\n{source}\n{}\n{stdout}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        stdout.lines().collect::<Vec<_>>(),
        expected,
        "{args:?} printed something else for:\n{source}"
    );
}

#[track_caller]
fn fails(source: &str, message: &str) {
    let out = nsl(&["run", "--target", "cpu"], source);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "accepted:\n{source}\n{stdout}");
    assert!(
        stderr.contains(message),
        "expected `{message}` for:\n{source}\ngot:\n{stderr}"
    );
}

/// NaN, inf, -inf and finite values of both signs, both zeros among them.
const X: &str = "let nan = tensor([0.0]).item() / tensor([0.0]).item()\n\
                 let inf = 1.0 / tensor([0.0]).item()\n\
                 let x = tensor([nan, inf, -inf, 1.5, -1.5, 0.0, -0.0])\n";

#[test]
fn relu_and_sign_keep_a_nan() {
    let relu = "tensor([NaN, inf, 0.0, 1.5, 0.0, 0.0, 0.0])";
    // As NumPy: `torch.sign` gives 0 for a NaN.
    let sign = "tensor([NaN, 1.0, -1.0, 1.0, -1.0, 0.0, 0.0])";
    let casts = ["x", "x.to(f64)", "x.to(bf16)", "x.to(fp16)"];
    let mut source = X.to_string();
    let mut expected = Vec::new();
    for x in casts {
        source += &format!("print(relu({x}))\nprint(sign({x}))\n");
        // The operand is a temporary, which the op may overwrite.
        source += &format!("print(relu({x} * 1.0))\nprint(sign({x} * 1.0))\n");
        expected.extend([relu, sign, relu, sign]);
    }
    prints(&["run", "--target", "cpu"], &source, &expected);
}

/// `relu` in a fused chain is its own loop.
#[test]
fn a_fused_relu_keeps_a_nan() {
    let source = format!(
        "@fuse\n\
         fn add_relu(a: Tensor, b: Tensor) -> Tensor:\n\
         \x20   return relu(a + b)\n\
         {X}\
         print(add_relu(x, zeros([7])))\n\
         print(add_relu(x.to(f64), zeros([7]).to(f64)))\n"
    );
    let relu = "tensor([NaN, inf, 0.0, 1.5, 0.0, 0.0, 0.0])";
    prints(&["run", "--target", "cpu"], &source, &[relu, relu]);
}

/// As PyTorch: `relu` hands a NaN input its gradient, so the NaN reaches the
/// weights behind it, and `abs` gives a NaN input no gradient.
#[test]
fn the_gradient_of_relu_at_a_nan_is_not_dropped() {
    let source = "let nan = tensor([0.0]).item() / tensor([0.0]).item()\n\
                  let x = tensor([nan, 2.0, -1.0, 0.0])\n\
                  let (l, g) = grad(x):\n\
                  \x20   let y = relu(x)\n\
                  \x20   sum((y - 1.0) * (y - 1.0))\n\
                  print(l)\n\
                  print(g)\n\
                  let (l2, g2) = grad(x):\n\
                  \x20   sum(relu(x) * tensor([3.0, 3.0, 3.0, 3.0]))\n\
                  print(g2)\n\
                  let (l3, g3) = grad(x):\n\
                  \x20   sum(abs(x))\n\
                  print(g3)\n";
    let expected = [
        "NaN",
        "tensor([NaN, 2.0, 0.0, 0.0])",
        "tensor([3.0, 3.0, 0.0, 0.0])",
        "tensor([0.0, 1.0, -1.0, 0.0])",
    ];
    prints(&["run", "--target", "cpu", "--tape-ad"], source, &expected);
    prints(&["run", "--target", "cpu", "--source-ad"], source, &expected);
}

/// `l1_loss` gives a NaN difference no gradient, as `abs` does. Source AD takes
/// it from the runtime's own rule (`nsl_l1_backward`), which must not use
/// `sign`: that now keeps the NaN.
#[test]
fn the_gradient_of_l1_loss_at_a_nan_is_zero() {
    let source = "from nsl.nn.losses import l1_loss\n\
                  let nan = tensor([0.0]).item() / tensor([0.0]).item()\n\
                  let w = tensor([nan, 2.0, -1.0, 0.0])\n\
                  let t = tensor([0.0, 0.0, 0.0, 0.0])\n\
                  let (l, g) = grad(w):\n\
                  \x20   l1_loss(w, t)\n\
                  print(l)\n\
                  print(g)\n";
    let expected = ["NaN", "tensor([0.0, 0.25, -0.25, 0.0])"];
    prints(&["run", "--target", "cpu", "--tape-ad"], source, &expected);
    let out = nsl(&["run", "--target", "cpu", "--source-ad"], source);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert!(
        !stderr.contains("falling back to tape"),
        "the tape differentiated it, so source AD's rule was not tested:\n{stderr}"
    );
    assert_eq!(stdout.lines().collect::<Vec<_>>(), expected, "{stderr}");
}

#[test]
fn math_sign_keeps_a_nan() {
    prints(
        &["run", "--target", "cpu"],
        "from nsl.math import sign\n\
         let nan = tensor([0.0]).item() / tensor([0.0]).item()\n\
         print(sign(nan))\n\
         print(sign(2.5))\n\
         print(sign(-2.5))\n\
         print(sign(-0.0))\n",
        &["NaN", "1", "-1", "0"],
    );
}

/// `Lion` steps by `sign`, so a NaN gradient reaches the weight, as with every
/// other optimizer. `sign(NaN) = 0` left that weight where it was for the rest
/// of training (its momentum stayed NaN), without a word.
#[test]
fn a_nan_gradient_reaches_the_weight_under_lion_as_under_adamw() {
    let program = |optimizer: &str| {
        format!(
            "model Linear:\n\
             \x20   w: Tensor = ones([2, 1])\n\
             \x20   fn forward(self, x: Tensor) -> Tensor:\n\
             \x20       return x @ self.w\n\
             let nan = tensor([0.0]).item() / tensor([0.0]).item()\n\
             let m = Linear()\n\
             let x = tensor([[1.0, nan], [1.0, 1.0]])\n\
             train(model = m, epochs = 2):\n\
             \x20   optimizer: {optimizer}(lr = 0.01)\n\
             \x20   step(batch):\n\
             \x20       let loss = sum(m.forward(x))\n\
             print(m.w[1, 0])\n"
        )
    };
    for optimizer in ["Lion", "AdamW"] {
        for mode in ["--tape-ad", "--source-ad"] {
            prints(&["run", "--target", "cpu", mode], &program(optimizer), &["NaN"]);
        }
    }
}

#[test]
fn multinomial_refuses_weights_that_are_no_distribution() {
    let message = "weights must be finite and not negative";
    fails("print(multinomial(tensor([-5.0, -1.0, 0.5]), 4))\n", message);
    fails("print(multinomial(tensor([1.0, -0.000001]), 4))\n", message);
    fails(
        "print(multinomial(tensor([1.0, 1.0 / tensor([0.0]).item()]), 1))\n",
        message,
    );
    fails(
        "print(multinomial(tensor([1.0, tensor([0.0]).item() / tensor([0.0]).item()]), 1))\n",
        message,
    );
    // The bad weight is in the second row.
    fails("print(multinomial(tensor([[1.0, 1.0], [1.0, -1.0]]), 1))\n", message);
    fails("print(multinomial(tensor([1.0, -1.0]).to(bf16), 1))\n", message);
    fails("print(multinomial(tensor([1.0, -1.0]).to(f64), 1))\n", message);
    fails(
        "print(multinomial(tensor([0.0, 0.0]), 1))\n",
        "sum of probabilities must be > 0",
    );
    // Each weight is finite, 1e308, and their sum is not.
    let huge = "1".to_string() + &"0".repeat(154) + ".0";
    fails(
        &format!("print(multinomial(tensor([1.0, 1.0]).to(f64) * {huge} * {huge}, 1))\n"),
        "sum of probabilities must be > 0 and finite",
    );
}

#[test]
fn multinomial_still_draws_from_weights_with_zeros() {
    prints(
        &["run", "--target", "cpu"],
        "print(multinomial(tensor([-0.0, 0.0, 2.0]), 3))\n\
         print(multinomial(tensor([[0.0, 5.0], [5.0, 0.0]]), 2))\n",
        &["tensor([2.0, 2.0, 2.0])", "tensor([[1.0, 1.0], [0.0, 0.0]])"],
    );
}

/// An f32 index tensor holds every integer up to 2^24.
#[test]
fn argmax_and_topk_refuse_an_index_f32_cannot_hold() {
    let message = "an f32 tensor cannot hold indices above 2^24";
    // The only 1 is at 16777217.
    let late = "let x = tensor_cat([zeros([16777217]), ones([1])], 0)\n";
    fails(&format!("{late}print(argmax(x, 0))\n"), message);
    fails(&format!("{late}print(x.argmax())\n"), message);
    fails(&format!("{late}print(topk(x, 1, 0)[\"indices\"])\n"), message);

    // An f64 tensor's indices are f64, which holds them.
    prints(
        &["run", "--target", "cpu"],
        &format!("{late}print(argmax(x.to(f64), 0))\n"),
        &["tensor([16777217.0])"],
    );

    // The only 1 is at 0: every index `topk` returns is exact.
    prints(
        &["run", "--target", "cpu"],
        "let x = tensor_cat([ones([1]), zeros([16777217])], 0)\n\
         let best = topk(x, 2, 0)\n\
         print(best[\"values\"])\n\
         print(best[\"indices\"])\n\
         print(argmax(x.reshape([2, 8388609]), 1))\n",
        &[
            "tensor([1.0, 0.0])",
            "tensor([0.0, 1.0])",
            "tensor([0.0, 0.0])",
        ],
    );
}
