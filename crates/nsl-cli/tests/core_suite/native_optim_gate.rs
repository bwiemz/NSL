//! The native Adam, AdamW and SGD steps against the tensor ops they replace.
//!
//! The compiler gives a stdlib step function a native kernel only when its
//! module is exactly the program the kernel implements. So a copy of the
//! standard library with one statement that does nothing added to each step is
//! the reference: the same program, run as tensor ops. Every program here is
//! run against both and must print the same numbers, to the last digit.
//!
//! Which path ran shows in the number of tensors freed
//! (`NSL_DEBUG_MEM_TRACE=1` prints one line each): the ops free several per
//! parameter and step, a kernel none. So a run in which every step was native
//! frees exactly what a run whose steps do nothing frees.

use std::path::{Path, PathBuf};
use std::process::Command;

use assert_cmd::prelude::*;

fn shipped_stdlib() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib")
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

/// A copy of the stdlib with `from` replaced by `to` in each of the optimizer
/// files named.
fn edited_stdlib(files: &[&str], from: &str, to: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    copy_dir(&shipped_stdlib(), dir.path());
    for name in files {
        let path = dir.path().join(format!("nsl/optim/{name}.nsl"));
        let source = std::fs::read_to_string(&path).unwrap();
        assert!(source.contains(from), "{name}.nsl has no `{from}`");
        std::fs::write(&path, source.replacen(from, to, 1)).unwrap();
    }
    dir
}

/// The reference: every step computes what it did, as tensor ops.
fn tensor_op_stdlib() -> tempfile::TempDir {
    edited_stdlib(&["adam", "adamw", "sgd"], "    copy_data(", "    let unused = 0.0\n    copy_data(")
}

/// Steps that return before doing anything, so that what a run of these frees
/// is what the rest of the program does.
fn idle_stdlib() -> tempfile::TempDir {
    edited_stdlib(&["adam", "adamw", "sgd"], "    copy_data(", "    return\n    copy_data(")
}

struct Run {
    stdout: String,
    tensor_frees: usize,
}

fn run(source: &str, stdlib: &Path, args: &[&str]) -> Run {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("steps.nsl");
    std::fs::write(&path, source).unwrap();
    let out = Command::cargo_bin("nsl")
        .unwrap()
        .env("NSL_STDLIB_PATH", stdlib)
        .env("NSL_DEBUG_MEM_TRACE", "1")
        .current_dir(dir.path())
        .arg("run")
        .arg(&path)
        .args(["--target", "cpu"])
        .args(args)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    let messages: Vec<&str> = stderr.lines().filter(|l| !l.contains("-trace]")).collect();
    assert!(out.status.success(), "run failed:\n{}", messages.join("\n"));
    Run {
        stdout: String::from_utf8(out.stdout).unwrap(),
        tensor_frees: stderr.matches("[tensor-trace] free").count(),
    }
}

/// Runs `source` on both stdlibs and checks that they print the same, then
/// returns the two runs.
fn same_as_tensor_ops(source: &str, args: &[&str]) -> (Run, Run) {
    let reference = tensor_op_stdlib();
    let native = run(source, &shipped_stdlib(), args);
    let ops = run(source, reference.path(), args);
    assert!(!ops.stdout.is_empty(), "nothing printed");
    for (i, (got, want)) in native.stdout.lines().zip(ops.stdout.lines()).enumerate() {
        assert_eq!(got, want, "line {} differs, {args:?}", i + 1);
    }
    assert_eq!(native.stdout.lines().count(), ops.stdout.lines().count());
    (native, ops)
}

const IMPORTS: &str = "\
from nsl.optim.adam import adam_step
from nsl.optim.adamw import adamw_step
from nsl.optim.sgd import sgd_step
";

/// One function per optimizer setting: six steps of it on nine elements, with
/// every special value among the gradients, printing all that it wrote.
fn small_case(name: &str, dtype: &str, states: usize, call: &str) -> String {
    let mut body = format!(
        "fn {name}():
    let p: Tensor<[9], {dtype}> = full([9], 0.7)
    let g: Tensor<[9], {dtype}> = zeros([9])
    let s1: Tensor<[9], {dtype}> = zeros([9])
    let s2: Tensor<[9], {dtype}> = zeros([9])
    let inf = 1.0e300 * 1.0e300
    for i in range(0, 9):
        p[i] = float(i) * 0.37 - 1.3
    for step in range(0, 6):
        let t = float(step + 1)
        for i in range(0, 9):
            g[i] = float((i * 37 + step * 11) % 101) / 47.0 - 1.07
        if step == 2:
            p[0] = -0.0
            g[0] = -0.0
            g[1] = 1.0e38
            g[2] = inf
            g[3] = inf - inf
            g[4] = 1.0e-45
            p[5] = 3.4e38
            g[5] = -3.4e38
            g[6] = -inf
        {call}
        print(p)
        print(s1)
"
    );
    if states == 2 {
        body.push_str("        print(s2)\n");
    }
    body
}

fn direct_calls() -> (String, usize) {
    let adam = [
        "adamw_step(p, g, s1, s2, 0.003, 0.9, 0.999, 1.0e-8, 0.01, t)",
        "adamw_step(p, g, s1, s2, 0.003, 0.9, 0.999, 1.0e-8, 0.0, t)",
        "adam_step(p, g, s1, s2, 0.01, 0.8, 0.99, 1.0e-6, 0.0, t)",
        "adam_step(p, g, s1, s2, 0.01, 0.8, 0.99, 1.0e-6, 0.02, t)",
    ];
    let mut calls: Vec<(usize, String)> = adam.iter().map(|c| (2, c.to_string())).collect();
    for nesterov in ["false", "true"] {
        for (momentum, dampening, decay) in [("0.0", "0.0", "0.0"), ("0.9", "0.0", "0.01"), ("0.95", "0.1", "0.0")] {
            calls.push((1, format!("sgd_step(p, g, s1, 0.05, {momentum}, {dampening}, {decay}, {nesterov})")));
        }
    }

    let mut source = String::from(IMPORTS);
    let mut names = Vec::new();
    for dtype in ["f32", "f64"] {
        for (states, call) in &calls {
            let name = format!("case{}", names.len());
            source.push_str(&small_case(&name, dtype, *states, call));
            names.push(name);
        }
    }
    for name in &names {
        source.push_str(&format!("{name}()\n"));
    }
    (source, names.len() * 6)
}

#[test]
fn every_step_has_the_bits_of_the_tensor_ops() {
    let (source, steps) = direct_calls();
    let (native, ops) = same_as_tensor_ops(&source, &[]);
    assert!(native.stdout.contains("NaN") && native.stdout.contains("inf"));
    // Some frees are the program's own, the same number in both runs.
    assert!(
        ops.tensor_frees >= native.tensor_frees + 5 * steps,
        "the kernels did not run: {} frees against {} for {steps} steps",
        native.tensor_frees,
        ops.tensor_frees
    );
}

/// A step large enough to run on several threads, and the operands a kernel
/// declines: a strided gradient and a bf16 parameter.
#[test]
fn large_and_declined_operands_match_too() {
    let source = format!(
        "{IMPORTS}
let p: Tensor = arange(0.0, 300000.0, 1.0) * 0.00001 - 1.5
let m: Tensor = zeros([300000])
let v: Tensor = zeros([300000])
for step in range(0, 3):
    let g: Tensor = arange(0.0, 300000.0, 1.0) * 0.000003 - 0.4
    adamw_step(p, g, m, v, 0.001, 0.9, 0.999, 1.0e-8, 0.01, float(step + 1))
    print(p.sum())
    print(m.sum())
    print(v.sum())
    print(p[0])
    print(p[299999])

let w: Tensor = arange(0.0, 6.0, 1.0).reshape([2, 3])
let vel: Tensor = zeros([2, 3])
let grad: Tensor = arange(0.0, 6.0, 1.0).reshape([3, 2])
for step in range(0, 3):
    sgd_step(w, grad.transpose(0, 1), vel, 0.1, 0.9, 0.0, 0.01, false)
    print(w)
    print(vel)

let half: Tensor<[4], bf16> = ones([4]).to(bf16)
let half_vel: Tensor<[4], bf16> = zeros([4]).to(bf16)
let half_grad: Tensor<[4], bf16> = ones([4]).to(bf16)
for step in range(0, 3):
    sgd_step(half, half_grad, half_vel, 0.1, 0.9, 0.0, 0.01, true)
    print(half.to(f32))
    print(half_vel.to(f32))
"
    );
    same_as_tensor_ops(&source, &[]);
}

/// The bits of every NaN, which printing does not show: each step on tensors
/// whose first elements meet NaNs of different signs and payloads in every
/// combination, saved and compared byte for byte.
#[test]
fn nan_signs_and_payloads_match_too() {
    const LEN: usize = 6 * 6 * 6 * 6;
    // A safetensors file of f32 vectors `p`, `g`, `m` and `v`.
    let mut header = String::new();
    let mut data = Vec::new();
    for (slot, name) in ["p", "g", "m", "v"].into_iter().enumerate() {
        let tag = 16 + slot as u32;
        // A quiet, a negative and a signalling NaN of this operand's own.
        let values = [0x7fc0_0000 | tag, 0xffc0_0000 | tag, 0x7f80_0000 | tag, 0, (-1.5_f32).to_bits(), f32::INFINITY.to_bits()];
        let start = data.len();
        for i in 0..LEN {
            data.extend_from_slice(&values[i / 6_usize.pow(slot as u32) % 6].to_le_bytes());
        }
        let comma = if slot == 0 { "" } else { "," };
        header.push_str(&format!(
            "{comma}\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{LEN}],\"data_offsets\":[{start},{}]}}",
            data.len()
        ));
    }
    let header = format!("{{{header}}}");
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&data);

    let steps = [
        ("adamw", "adamw_step(p, g, m, v, 0.001, 0.9, 0.999, 1.0e-8, 0.01, t)"),
        ("adam", "adam_step(p, g, m, v, 0.001, 0.9, 0.999, 1.0e-8, 0.0, t)"),
        ("sgd", "sgd_step(p, g, m, 0.05, 0.9, 0.1, 0.01, false)"),
        ("nesterov", "sgd_step(p, g, m, 0.05, 0.9, 0.0, 0.0, true)"),
    ];
    let mut source = String::from(IMPORTS);
    for (name, call) in steps {
        source.push_str(&format!(
            "
fn {name}():
    let d = load_safetensors(\"in.safetensors\")
    let p = d[\"p\"]
    let g = d[\"g\"]
    let m = d[\"m\"]
    let v = d[\"v\"]
    for step in range(0, 2):
        let t = float(step + 1)
        {call}
    save_safetensors({{\"p\": p, \"m\": m, \"v\": v}}, \"{name}.safetensors\")

{name}()
"
        ));
    }

    let outputs = |stdlib: &Path| {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("in.safetensors"), &file).unwrap();
        std::fs::write(dir.path().join("steps.nsl"), &source).unwrap();
        Command::cargo_bin("nsl")
            .unwrap()
            .env("NSL_STDLIB_PATH", stdlib)
            .current_dir(dir.path())
            .args(["run", "steps.nsl", "--target", "cpu"])
            .assert()
            .success();
        steps.map(|(name, _)| std::fs::read(dir.path().join(format!("{name}.safetensors"))).unwrap())
    };
    let reference = tensor_op_stdlib();
    let (native, ops) = (outputs(&shipped_stdlib()), outputs(reference.path()));
    for ((name, _), (got, want)) in steps.iter().zip(native.iter().zip(&ops)) {
        assert!(got == want, "{name}: the saved bits differ");
    }
}

/// Train blocks, on a model whose weights are all `Tensor` fields and, for f32,
/// with an `nn.Linear` head.
fn train_program(dtype: &str, optimizer: &str, extra: &str, decorator: &str) -> String {
    let (head, head_forward, head_weight) = if dtype == "f32" {
        ("head: Linear = Linear(7, 3)", "self.head.forward(h)", "m.head.w[i, j]")
    } else {
        ("head: Tensor<[7, 3], f64> = full([7, 3], 0.05)", "h @ self.head", "m.head[i, j]")
    };
    // `Linear` stores its weight as `[out_features, in_features]`.
    let (i, j) = if dtype == "f32" { (3, 7) } else { (7, 3) };
    let print_head = if dtype == "f32" { "print(m.head.w)\nprint(m.head.b)" } else { "print(m.head)" };
    format!(
        "from nsl.nn.losses import mse_loss
from nsl.nn.layers import Linear

model Net:
    w: Tensor<[5, 7], {dtype}> = full([5, 7], 0.11)
    b: Tensor<[7], {dtype}> = full([7], 0.02)
    {head}

    fn forward(self, x: Tensor) -> Tensor:
        let h = relu(x @ self.w + self.b)
        return {head_forward}

let m = Net()
for i in range(0, 5):
    for j in range(0, 7):
        m.w[i, j] = float((i * 13 + j * 7) % 17) / 19.0 - 0.4
for i in range(0, {i}):
    for j in range(0, {j}):
        {head_weight} = float((i * 5 + j * 11) % 23) / 29.0 - 0.35
let x: Tensor<[9, 5], {dtype}> = zeros([9, 5])
let y: Tensor<[9, 3], {dtype}> = zeros([9, 3])
for i in range(0, 9):
    for j in range(0, 5):
        x[i, j] = float((i * 31 + j * 17) % 41) / 21.0 - 0.9
    for j in range(0, 3):
        y[i, j] = float((i * 3 + j * 29) % 37) / 13.0 - 1.2

{decorator}
train(model = m, epochs = 8{extra}):
    optimizer: {optimizer}
    step(batch):
        let loss = mse_loss(m.forward(x), y)
    callbacks:
        on_step(step, loss):
            print(loss)

print(m.w)
print(m.b)
{print_head}
"
    )
}

#[test]
fn train_blocks_match_under_both_autodiff_modes() {
    let cases = [
        ("f32", "SGD(lr = 0.02, momentum = 0.9, weight_decay = 0.01)", "", ""),
        ("f32", "Adam(lr = 0.01, beta1 = 0.8, beta2 = 0.99, eps = 1.0e-6)", "", ""),
        ("f32", "AdamW(lr = 0.01, weight_decay = 0.01)", ", grad_clip = 0.5", ""),
        ("f32", "AdamW(lr = 0.01, weight_decay = 0.0)", ", grad_accumulation = 4", "@fase(mode = off)"),
        ("f64", "SGD(lr = 0.02, momentum = 0.9, dampening = 0.1, nesterov = true)", "", ""),
        ("f64", "AdamW(lr = 0.01, weight_decay = 0.01)", "", ""),
    ];
    let idle = idle_stdlib();
    for (dtype, optimizer, extra, decorator) in cases {
        let source = train_program(dtype, optimizer, extra, decorator);
        // No flag is tape AD, the default.
        for ad in [&[][..], &["--source-ad"]] {
            let (native, ops) = same_as_tensor_ops(&source, ad);
            let none = run(&source, idle.path(), ad).tensor_frees;
            assert_eq!(native.tensor_frees, none, "{optimizer} {ad:?}: a step ran as tensor ops");
            assert!(ops.tensor_frees > none, "{optimizer} {ad:?}: the frees do not tell the paths apart");
        }
    }
}

/// What a user writes is what runs, whether they edit the standard library's
/// step or copy it into their program.
#[test]
fn an_edited_or_copied_step_is_compiled_as_written() {
    let program = "\
from nsl.optim.adamw import adamw_step

let p: Tensor = full([4], 1.0)
let g: Tensor = full([4], 0.5)
let m: Tensor = zeros([4])
let v: Tensor = zeros([4])
adamw_step(p, g, m, v, 0.1, 0.9, 0.999, 1.0e-8, 0.0, 1.0)
print(p[0])
";
    let first = |source: &str, stdlib: &Path| -> f64 {
        run(source, stdlib, &[]).stdout.trim().parse().unwrap()
    };
    // The first AdamW step moves each element by the learning rate.
    let shipped = first(program, &shipped_stdlib());
    assert!((shipped - 0.9).abs() < 1e-6, "{shipped}");

    let doubled = edited_stdlib(&["adamw"], "param - step_update)", "param - step_update * 2.0)");
    let got = first(program, doubled.path());
    assert!((got - 0.8).abs() < 1e-6, "the edit was ignored: {got}");

    // A user's own function of the same name, with a sign flipped.
    let own = std::fs::read_to_string(shipped_stdlib().join("nsl/optim/adamw.nsl")).unwrap();
    let own = own.replace("param - step_update)", "param + step_update)");
    let copied = program.replace("from nsl.optim.adamw import adamw_step\n", &own);
    let got = first(&copied, &shipped_stdlib());
    assert!((got - 1.1).abs() < 1e-6, "the copy was not what ran: {got}");
}
