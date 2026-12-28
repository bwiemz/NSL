//! A train step or callback that stores a computed tensor in a parameter of the
//! model being trained (`m.w = clamp(m.w, -1.0, 1.0)`) stopped that parameter
//! from training: the optimizer went on updating the tensor it collected at
//! setup, which nothing read any more. With one parameter the run died on a
//! "gradient for NONE of the parameters".
//!
//! The stored values now go into the parameter the optimizer steps, as the
//! in-place write PyTorch needs for this (`w.copy_(w.clamp(-1, 1))` under
//! `no_grad`). A field the loss does not read (a count, an average, a
//! snapshot) and state the forward keeps (a running mean, a recurrent `h`)
//! are no weights: they are a PyTorch buffer, assigned as written. Every
//! expected number is PyTorch's for that program.

use std::path::Path;
use std::process::{Command, Output};

fn stdlib() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib")
}

/// Tape AD and source AD.
const BOTH_AD: [&[&str]; 2] = [&[], &["--source-ad"]];
const SOURCE_AD: [&[&str]; 1] = [&["--source-ad"]];

fn nsl(dir: &Path, source: &str, args: &[&str]) -> Output {
    let program = dir.join("program.nsl");
    std::fs::write(&program, source).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .arg(&program)
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", stdlib())
        .env("MALLOC_PERTURB_", "165")
        .output()
        .unwrap()
}

#[track_caller]
fn prints(modes: &[&[&str]], source: &str, expected: &[f64]) {
    for flags in modes {
        let dir = tempfile::tempdir().unwrap();
        let mut args = vec!["run"];
        args.extend(*flags);
        let out = nsl(dir.path(), source, &args);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "{flags:?}: {:?}\n{stdout}\n{}\nprogram:\n{source}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        let got: Vec<f64> = stdout
            .split_whitespace()
            .map(|v| v.parse().unwrap_or_else(|_| panic!("not a number: {v:?}\n{stdout}")))
            .collect();
        let close = got.len() == expected.len()
            && got
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() <= 2e-5 * b.abs().max(1.0));
        assert!(
            close,
            "{flags:?}: printed {got:?}\nexpected {expected:?}\nprogram:\n{source}"
        );
    }
}

#[track_caller]
fn refuses(modes: &[&[&str]], source: &str, message: &str) {
    for flags in modes {
        let dir = tempfile::tempdir().unwrap();
        let mut args = vec!["run"];
        args.extend(*flags);
        let out = nsl(dir.path(), source, &args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && stderr.contains(message),
            "{flags:?}: {:?}, expected a refusal containing {message:?}\n{}\n{stderr}\nprogram:\n{source}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
        );
    }
}

#[test]
fn a_weight_assigned_in_a_callback_or_the_step_keeps_training() {
    let two = r#"
model Net:
    w: Tensor = ones([2])
    b: Tensor = ones([2])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w + self.b

let m = Net()
let x = ones([2])

train(model = m, epochs = 3):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let loss = sum(m.forward(x))
    callbacks:
        on_step(step, loss):
            m.w = clamp(m.w, -1.0, 1.0)
            print(m.w.sum().item())
            print(m.b.sum().item())
"#;
    prints(&BOTH_AD, two, &[1.8, 1.8, 1.6, 1.6, 1.4, 1.4]);

    // The only parameter: this died with "gradient for NONE". Through a name,
    // and straight from the expression.
    for assign in ["let v = m.w * 0.5\n            m.w = v", "m.w = m.w * 0.5", "m.w *= 0.5"] {
        let one = format!(
            r#"
model Net:
    w: Tensor = ones([2])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

let m = Net()
let x = ones([2])

train(model = m, epochs = 3):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let loss = sum(m.forward(x))
    callbacks:
        on_step(step, loss):
            {assign}
            print(m.w.sum().item())

print(m.w.sum().item())
"#
        );
        prints(&BOTH_AD, &one, &[0.9, 0.35, 0.075, 0.075]);
    }
}

/// AdamW, an accumulation window of two and a gradient clip, so that the
/// deferred accumulators and the clip see the same parameters.
#[test]
fn accumulation_and_clipping_see_the_assigned_weights() {
    let program = |in_step: &str, in_callback: &str| {
        format!(
            r#"
model Net:
    w: Tensor = ones([3])
    b: Tensor = ones([3])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w + self.b

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 6, grad_accumulation = 2, grad_clip = 1.0):
    optimizer: AdamW(lr = 0.1, weight_decay = 0.1)
    step(batch):
        {in_step}
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            {in_callback}
            print(m.w.sum().item())
            print(m.b.sum().item())
"#
        )
    };
    let clamp = "m.w = clamp(m.w, -0.75, 0.75)";
    prints(
        &BOTH_AD,
        &program("let n = 0", clamp),
        &[
            2.25, 3.0, 1.9275, 2.67, 1.9275, 2.67, 1.60812, 2.3432, 1.60812, 2.3432, 1.29186,
            2.01958,
        ],
    );
    prints(
        &BOTH_AD,
        &program(clamp, "let n = 0"),
        &[
            2.25, 3.0, 1.9275, 2.67, 1.9275, 2.67, 1.6082, 2.34328, 1.6082, 2.34328, 1.29204,
            2.01977,
        ],
    );
}

#[test]
fn sub_models_and_block_arrays_keep_training() {
    let source = r#"
model Blk:
    w: Tensor = ones([3])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

model Inner:
    blk: Blk = Blk()

    fn forward(self, x: Tensor) -> Tensor:
        return self.blk.forward(x)

model Net:
    blocks: [Blk; 2] = [Blk(), Blk()]
    deep: Inner = Inner()

    fn forward(self, x: Tensor) -> Tensor:
        let h = x
        for block in self.blocks:
            h = block.forward(h)
        return self.deep.forward(h)

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 4):
    optimizer: AdamW(lr = 0.05, weight_decay = 0.1)
    step(batch):
        let d = m.forward(x) - t
        let loss = sum(d * d) * 0.1
    callbacks:
        on_step(step, loss):
            for block in m.blocks:
                block.w = clamp(block.w, -0.9, 0.9)
            m.deep.blk.w = m.deep.blk.w * 0.95
            print(m.blocks[0].w.sum().item())
            print(m.blocks[1].w.sum().item())
            print(m.deep.blk.w.sum().item())
"#;
    prints(
        &BOTH_AD,
        source,
        &[
            2.7, 2.7, 2.69325, 2.54329, 2.54329, 2.4097, 2.39495, 2.39495, 2.14804, 2.25615,
            2.25615, 1.90798,
        ],
    );
}

/// What the runtime puts in a field is its own copy, and reading a field may
/// take no reference: an argument, an element of a list, struct or dict
/// literal, the list a `for` walks, or a tied field the program never assigns
/// by name. The next store to the field must not free it while it is read.
#[test]
fn a_field_read_outlasts_the_stores_that_follow_it() {
    let in_the_step = r#"
struct Held:
    t: Tensor

model Net:
    w: Tensor = ones([3])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

fn scale(m: Net, by: float):
    let v = m.w * by
    m.w = v

fn after(q: Tensor, m: Net) -> Tensor:
    scale(m, 1.0)
    let junk = ones([3]) * 7.0
    return sum(q)

let m = Net()
let x = arange(1.0, 4.0)

train(model = m, epochs = 3):
    optimizer: SGD(lr = 0.01)
    step(batch):
        m.w = m.w * 0.5
        let arg = after(m.w, m)
        let parts = [m.w]
        let held = Held(t=m.w)
        let named = {"w": m.w}
        scale(m, 1.0)
        let junk = ones([3]) * 7.0
        let rows = zeros([1])
        for q in [m.w]:
            scale(m, 1.0)
            let more = ones([3]) * 9.0
            rows = sum(q)
        let loss = sum(m.forward(x)) + arg + sum(parts[0]) + sum(held.t) + sum(named["w"]) + sum(rows)
    callbacks:
        on_step(step, loss):
            print(loss.item())
            print(m.w.sum().item())
"#;
    prints(
        &BOTH_AD,
        in_the_step,
        &[10.5, 1.29, 4.505, 0.435, 1.5075, 0.0075],
    );

    // `b` is `a`'s tensor and no statement assigns it: `m.b` is a borrow.
    let tied = r#"
model Tied(t: Tensor):
    a: Tensor = t
    b: Tensor = t

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.a + x * self.b

fn scale(m: Tied, by: float):
    let v = m.a * by
    m.a = v

let s = ones([3])
let m = Tied(s)
let x = arange(1.0, 4.0)

train(model = m, epochs = 3):
    optimizer: SGD(lr = 0.01)
    step(batch):
        let loss = sum(m.forward(x))
    callbacks:
        on_step(step, loss):
            scale(m, 0.5)
            let q = m.b
            scale(m, 1.0)
            let junk = ones([3]) * 7.0
            print(q.sum().item())
            print(m.b.sum().item())
"#;
    prints(&BOTH_AD, tied, &[1.44, 1.44, 0.66, 0.66, 0.27, 0.27]);
}

/// An adapter weight stored by name stays the side table's after the name is
/// gone: the next store to the slot releases what the slot held. The weights
/// are random, so what is checked is that each printed pair is the value
/// after one call of `put` and after two.
#[test]
fn an_adapter_weight_stored_by_name_is_not_freed_with_the_name() {
    let source = r#"
model Net:
    w: Tensor = ones([4, 4]) * 0.3

    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

@adapter(type=lora, target=["Net.w"], rank=2, alpha=2)
let m = Net()
let x = ones([2, 4])

fn put(mm: Net):
    let v = mm.lora_A_Net_w__lora * 0.9
    mm.lora_A_Net_w__lora = v

train(model = m, epochs = 3):
    optimizer: SGD(lr = 0.01)
    step(batch):
        put(m)
        let loss = sum(m.forward(x))
    callbacks:
        on_step(step, loss):
            put(m)
            let q = m.lora_A_Net_w__lora
            put(m)
            let v2 = m.lora_A_Net_w__lora * 1.0
            m.lora_A_Net_w__lora = v2
            print(sum(q).item())
            print(sum(v2).item())

print(sum(m.lora_A_Net_w__lora).item())
"#;
    for flags in BOTH_AD {
        let dir = tempfile::tempdir().unwrap();
        let mut args = vec!["run"];
        args.extend(flags);
        let out = nsl(dir.path(), source, &args);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "{flags:?}: {:?}\n{stdout}\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        let got: Vec<f64> = stdout.split_whitespace().filter_map(|v| v.parse().ok()).collect();
        assert_eq!(got.len(), 7, "{flags:?}: {stdout}");
        for pair in got[..6].chunks(2) {
            assert!(
                pair[0] != 0.0 && (pair[1] - 0.9 * pair[0]).abs() <= 1e-4 * pair[0].abs(),
                "{flags:?}: {stdout}"
            );
        }
        assert!((got[6] - got[5]).abs() <= 1e-4 * got[5].abs(), "{flags:?}: {stdout}");
    }
}

#[test]
fn tied_weights_stay_tied() {
    let source = r#"
model Net:
    a: Tensor = ones([3])
    b: Tensor = ones([3])

    fn forward(self, x: Tensor) -> Tensor:
        let h = x * self.a
        return h * self.b

let m = Net()
m.b = m.a
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 4):
    optimizer: SGD(lr = 0.005, momentum = 0.9)
    step(batch):
        m.a = m.a * 0.9
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            m.b = m.b * 0.5
            print(m.a.sum().item())
            print(m.b.sum().item())
            m.a = m.a * 1.5
            print(m.b.sum().item())
"#;
    prints(
        &BOTH_AD,
        source,
        &[
            1.24794, 1.24794, 1.87191, 0.728459, 0.728459, 1.09269, 0.385584, 0.385584, 0.578376,
            0.16429, 0.16429, 0.246434,
        ],
    );
}

/// Between two weights the loss reaches, assigning one to the other's field is
/// PyTorch's rebinding: a tie, or a swap.
#[test]
fn tying_and_swapping_weights_during_training() {
    // Under `--source-ad` the accumulation window files gradients by the name
    // read, so the part read as `m.b` has to move to `a`'s accumulator.
    let tie = r#"
model Net:
    a: Tensor = ones([3])
    b: Tensor = ones([3]) * 0.5

    fn forward(self, x: Tensor) -> Tensor:
        let h = x * self.a
        return h * self.b

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 8, grad_accumulation = 2):
    optimizer: AdamW(lr = 0.05, weight_decay = 0.1)
    step(batch):
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            if step == 4:
                m.b = m.a
            print(m.a.sum().item())
            print(m.b.sum().item())
"#;
    prints(
        &BOTH_AD,
        tie,
        &[
            3.0, 1.5, 2.835, 1.3425, 2.835, 1.3425, 2.67331, 2.67331, 2.67331, 2.67331, 2.54174,
            2.54174, 2.54174, 2.54174, 2.39883, 2.39883,
        ],
    );

    let swap = r#"
model Net:
    a: Tensor = ones([3])
    b: Tensor = ones([3]) * 2.0

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.a + self.b

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 5):
    optimizer: SGD(lr = 0.01, momentum = 0.9)
    step(batch):
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            if step == 1:
                let u = m.a
                m.a = m.b
                m.b = u
            if step == 2:
                m.b = m.a
            if step == 3:
                m.b = m.b * 0.5
            print(m.a.sum().item())
            print(m.b.sum().item())
"#;
    prints(
        &BOTH_AD,
        swap,
        &[
            5.76, 2.48, 4.9152, 4.9152, 1.62667, 1.62667, -0.12073, -0.12073, -1.53571, -1.53571,
        ],
    );
}

/// A field the loss never reaches is no weight: it keeps what the program put
/// there, is not stepped itself, and copying it into a weight or back leaves
/// the weight trained.
#[test]
fn a_field_the_loss_never_reaches_keeps_what_the_program_stored() {
    let snapshot = r#"
model Net:
    w: Tensor = ones([3])
    ema: Tensor = zeros([3])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])
let k = 0

train(model = m, epochs = 4):
    optimizer: SGD(lr = 0.02)
    step(batch):
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            if k == 0:
                m.ema = m.w
            else:
                m.ema = m.ema * 0.5 + m.w * 0.5
            k = k + 1
            print(m.w.sum().item())
            print(m.ema.sum().item())
"#;
    // `m.ema = m.w` is Python's alias, so the first average is of `w` with
    // itself.
    prints(
        &BOTH_AD,
        snapshot,
        &[2.44, 2.44, 2.0368, 2.0368, 1.73958, 1.88819, 1.51499, 1.70159],
    );

    // Try the average, then put the weights back.
    let restore = r#"
model Net:
    w: Tensor = ones([3])
    ema: Tensor = ones([3]) * 0.5

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 3):
    optimizer: SGD(lr = 0.02)
    step(batch):
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            let backup = m.w.clone()
            m.w = m.ema
            print(sum(m.forward(x)).item())
            m.w = backup
            print(m.w.sum().item())
            print(m.ema.sum().item())
"#;
    prints(
        &BOTH_AD,
        restore,
        &[3.0, 2.44, 1.5, 3.0, 2.0368, 1.5, 3.0, 1.73958, 1.5],
    );

    // Counts and an average under AdamW's weight decay, which must not touch
    // them.
    let counted = r#"
model Net:
    w: Tensor = ones([3])
    ema: Tensor = zeros([3])
    count: Tensor = zeros([1])
    seen: Tensor = zeros([1])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 4, grad_accumulation = 2):
    optimizer: AdamW(lr = 0.1, weight_decay = 0.1)
    step(batch):
        m.seen = m.seen + 1.0
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            m.ema = m.ema * 0.5 + m.w * 0.5
            m.count = m.count + 1.0
            print(m.w.sum().item())
            print(m.ema.sum().item())
            print(m.count.sum().item())
            print(m.seen.sum().item())
"#;
    prints(
        &BOTH_AD,
        counted,
        &[
            3.0, 1.5, 1.0, 1.0, 2.67, 2.085, 2.0, 2.0, 2.67, 2.3775, 3.0, 3.0, 2.34472, 2.36111,
            4.0, 4.0,
        ],
    );

    // The same from the step itself, where the loss reads what was stored.
    let in_step = r#"
model Net:
    w: Tensor = ones([3])
    ema: Tensor = ones([3]) * 0.5
    best: Tensor = zeros([3])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])
let k = 0

train(model = m, epochs = 6):
    optimizer: SGD(lr = 0.01, momentum = 0.9)
    step(batch):
        if k == 2:
            m.w = m.ema
        if k == 4:
            m.w = m.best
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            k = k + 1
            m.ema = m.ema * 0.5 + m.w * 0.5
            if k == 1:
                m.best = m.w
                m.best[0] = 7.0
            if k == 3:
                m.best = m.w.clone()
            print(m.w.sum().item())
            print(m.ema.sum().item())
            print(m.best.sum().item())
"#;
    // `m.best = m.w` is an alias: the write through it is a write to `w`.
    prints(
        &BOTH_AD,
        in_step,
        &[
            8.74, 2.11, 8.74, 8.1268, 5.1184, 8.1268, 4.32599, 4.72219, 4.32599, 3.46099, 4.09159,
            4.32599, 3.39567, 3.74363, 4.32599, 2.50023, 3.12193, 4.32599,
        ],
    );
}

#[test]
fn a_weight_whose_gradient_is_zero_is_still_a_weight() {
    // `b` starts at zero, so `a`'s first gradient is all zeros: AdamW's decay
    // applies to it all the same.
    let zero = r#"
model Net:
    a: Tensor = ones([3])
    b: Tensor = zeros([3])

    fn forward(self, x: Tensor) -> Tensor:
        return (x * self.a) * self.b + x

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 3):
    optimizer: AdamW(lr = 0.1, weight_decay = 0.1)
    step(batch):
        m.a = clamp(m.a, -2.0, 2.0)
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            m.a = m.a * 1.0
            print(m.a.sum().item())
            print(m.b.sum().item())
"#;
    prints(
        &BOTH_AD,
        zero,
        &[2.97, -0.3, 3.16354, -0.595621, 3.38401, -0.886916],
    );

    // The loss reads `d` from the third step on, and it has to train then.
    let late = r#"
model Net:
    g: Tensor = ones([3])
    d: Tensor = ones([3])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.g

let m = Net()
let x = arange(1.0, 4.0)
let k = 0

train(model = m, epochs = 6):
    optimizer: SGD(lr = 0.01, momentum = 0.9)
    step(batch):
        let loss = sum(m.forward(x))
        if k >= 2:
            loss = loss + sum(m.d * m.d)
    callbacks:
        on_step(step, loss):
            k = k + 1
            m.d = m.d * 0.5
            print(m.d.sum().item())
"#;
    prints(&BOTH_AD, late, &[1.5, 0.75, 0.3675, 0.17333, 0.07555, 0.02701]);

    // `a`'s gradient is zero at every step, and AdamW decays it all the same.
    let dead = r#"
model Net:
    a: Tensor = ones([3])
    w: Tensor = ones([3])
    _gate: Tensor = zeros([3])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w + (x * self.a) * self._gate

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 3):
    optimizer: AdamW(lr = 0.1, weight_decay = 0.1)
    step(batch):
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            m.a = m.a * 1.0
            print(m.a.sum().item())
            print(m.w.sum().item())
"#;
    prints(&BOTH_AD, dead, &[2.97, 2.67, 2.9403, 2.34472, 2.9109, 2.0253]);
}

#[test]
fn assignments_from_helpers_and_in_other_dtypes() {
    // A `@no_grad` helper in the step, `*=` in the callback.
    let no_grad = r#"
model Net:
    w: Tensor = ones([3])
    b: Tensor = ones([3])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w + self.b

@no_grad
fn shrink(n: Net):
    n.w *= 0.5

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 4):
    optimizer: SGD(lr = 0.05, momentum = 0.9)
    step(batch):
        shrink(m)
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            m.b *= 0.9
            print(m.w.sum().item())
            print(m.b.sum().item())
"#;
    prints(
        &BOTH_AD,
        no_grad,
        &[0.2, 2.16, -1.418, 1.2726, -1.82128, 0.591786, -1.4972, 0.170612],
    );

    // Perturb, take the gradient there, and step from where the weights were.
    let perturbed = r#"
model Net:
    w: Tensor = ones([3])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 4):
    optimizer: SGD(lr = 0.02, momentum = 0.9)
    step(batch):
        let w0 = m.w
        m.w = m.w + 0.25
        let d = m.forward(x) - t
        let loss = sum(d * d)
        m.w = w0
    callbacks:
        on_step(step, loss):
            print(m.w.sum().item())
"#;
    prints(&BOTH_AD, perturbed, &[2.3, 1.166, -0.0497199, -1.02739]);

    // An f64 value goes into the f32 weight.
    let converted = r#"
model Net:
    w: Tensor = ones([3])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 4):
    optimizer: SGD(lr = 0.01, momentum = 0.9)
    step(batch):
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            m.w = m.w.to(f64) * 0.9
            print(m.w.sum().item())
"#;
    prints(&BOTH_AD, converted, &[2.448, 1.78135, 1.10053, 0.48855]);
}

/// Only a pure update of the weight is taken as an in-place write: a value
/// computed from other weights keeps its gradient to them.
#[test]
fn a_value_computed_from_other_weights_still_passes_them_its_gradient() {
    let source = r#"
model Net:
    v: Tensor = ones([3])
    g: Tensor = ones([3]) * 0.5
    w: Tensor = zeros([3])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 4):
    optimizer: AdamW(lr = 0.05, weight_decay = 0.1)
    step(batch):
        m.w = m.v * m.g
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            print(m.v.sum().item())
            print(m.g.sum().item())
            print(m.w.sum().item())
"#;
    prints(
        &BOTH_AD,
        source,
        &[
            2.835, 1.3425, 1.5, 2.67331, 1.18758, 1.26866, 2.51678, 1.03656, 1.05826, 2.36719,
            0.890741, 0.869597,
        ],
    );
}

/// A plain `Tensor` field is collected as a parameter, but what the forward
/// keeps there from the data is the model's state: the optimizer must not step
/// it, and its shape may change.
#[test]
fn state_kept_by_the_forward_is_not_stepped() {
    let running_mean = r#"
model Norm:
    w: Tensor = ones([3])
    mean: Tensor = zeros([3])

    fn forward(self, x: Tensor) -> Tensor:
        self.mean = self.mean * 0.5 + x * 0.5
        return (x - self.mean) * self.w

let m = Norm()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 4):
    optimizer: SGD(lr = 0.05)
    step(batch):
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            print(m.w.sum().item())
            print(m.mean.sum().item())
"#;
    prints(
        &BOTH_AD,
        running_mean,
        &[2.65, 3.0, 2.57781, 4.5, 2.56053, 5.25, 2.55625, 5.625],
    );

    // A recurrent `h`, kept by the forward or by the step itself.
    let recurrent = |forward: &str, step: &str| {
        format!(
            r#"
model Cell:
    w: Tensor = ones([3]) * 0.5
    u: Tensor = ones([3]) * 0.25
    h: Tensor = zeros([3])

    fn forward(self, x: Tensor) -> Tensor:
        {forward}

let m = Cell()
let x = arange(1.0, 4.0) * 0.1
let t = ones([3])

train(model = m, epochs = 4):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let out = m.forward(x)
        let d = out - t
        let loss = sum(d * d)
        {step}
    callbacks:
        on_step(step, loss):
            print(m.w.sum().item())
            print(m.h.sum().item())
"#
        )
    };
    let states = [
        1.60454, 0.29851, 1.70345, 0.39507, 1.79911, 0.44735, 1.89193, 0.49185,
    ];
    let by_forward = recurrent(
        "let n = tanh(x * self.w + self.h * self.u)\n        self.h = n\n        return n",
        "let n = 0",
    );
    prints(&BOTH_AD, &by_forward, &states);
    let by_step = recurrent("return tanh(x * self.w + self.h * self.u)", "m.h = out");
    prints(&BOTH_AD, &by_step, &states);

    // A cache that grows.
    let cache = r#"
model Net:
    w: Tensor = ones([3])
    seen: Tensor = ones([1])

    fn forward(self, x: Tensor) -> Tensor:
        let past = sum(self.seen)
        self.seen = tensor_cat([self.seen, x * 0.1], 0)
        return x * self.w + past

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 4):
    optimizer: SGD(lr = 0.01)
    step(batch):
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            print(m.w.sum().item())
            print(m.seen.sum().item())
"#;
    prints(
        &BOTH_AD,
        cache,
        &[2.6, 1.6, 2.1816, 2.2, 1.74488, 2.8, 1.29006, 3.4],
    );
}

/// The same kept by the step itself. Both already printed PyTorch's buffer
/// values and still do.
#[test]
fn state_kept_by_the_step_is_not_stepped() {
    let mean = r#"
model Net:
    w: Tensor = ones([3])
    mean: Tensor = zeros([3])

    fn forward(self, x: Tensor) -> Tensor:
        let a = 0
        return x * self.w

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 4):
    optimizer: SGD(lr = 0.02, momentum = 0.9)
    step(batch):
        m.mean = m.mean * 0.5 + x * 0.5
        let d = m.forward(x - m.mean) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            let c = 0
            print(m.w.sum().item())
            print(m.mean.sum().item())
"#;
    prints(
        &BOTH_AD,
        mean,
        &[2.86, 3.0, 2.70145, 4.5, 2.55131, 5.25, 2.41449, 5.625],
    );

    let cached_input = r#"
model Net:
    w: Tensor = ones([3])
    cache: Tensor = zeros([3])

    fn forward(self, x: Tensor) -> Tensor:
        let a = 0
        return x * self.w

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 4):
    optimizer: SGD(lr = 0.02, momentum = 0.9)
    step(batch):
        m.cache = x
        let d = m.forward(x) - m.cache
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            let c = 0
            print(m.w.sum().item())
            print(m.cache.sum().item())
"#;
    prints(&BOTH_AD, cached_input, &[3.0, 6.0, 3.0, 6.0, 3.0, 6.0, 3.0, 6.0]);
}

/// What a `@no_grad` function or method stores, and noise added to a weight,
/// are new values of the weight.
#[test]
fn a_no_grad_clip_and_weight_noise_keep_the_weight_trained() {
    for clipped in [r#"
model Net:
    w: Tensor = ones([3])

    fn forward(self, x: Tensor) -> Tensor:
        let a = 0
        return x * self.w

@no_grad
fn clip(n: Net):
    let c = clamp(n.w, -0.7, 0.7)
    n.w = c

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 4):
    optimizer: SGD(lr = 0.02, momentum = 0.9)
    step(batch):
        clip(m)
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            let c = 0
            print(m.w.sum().item())
"#, r#"
model Net:
    w: Tensor = ones([3])

    @no_grad
    fn clip(self):
        self.w = clamp(self.w, -0.7, 0.7)

    fn forward(self, x: Tensor) -> Tensor:
        let a = 0
        return x * self.w

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 4):
    optimizer: SGD(lr = 0.02, momentum = 0.9)
    step(batch):
        m.clip()
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            let c = 0
            print(m.w.sum().item())
"#] {
        prints(&BOTH_AD, clipped, &[1.708, 1.07296, 0.39216, -0.15534]);
    }
    for noisy in [r#"
model Net:
    w: Tensor = ones([3])

    fn forward(self, x: Tensor) -> Tensor:
        let a = 0
        return x * self.w

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 4):
    optimizer: SGD(lr = 0.02, momentum = 0.9)
    step(batch):
        m.w = m.w + randn([3]) * 0.0
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            let c = 0
            print(m.w.sum().item())
"#, r#"
model Net:
    w: Tensor = ones([3])

    fn forward(self, x: Tensor) -> Tensor:
        self.w = self.w + randn([3]) * 0.0
        return x * self.w

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 4):
    optimizer: SGD(lr = 0.02, momentum = 0.9)
    step(batch):
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            let c = 0
            print(m.w.sum().item())
"#] {
        prints(&BOTH_AD, noisy, &[2.44, 1.5328, 0.56022, -0.22191]);
    }
}

/// A constraint the forward applies to its own weight trains it too: this died
/// with "gradient for NONE".
#[test]
fn a_weight_clamped_by_the_forward_keeps_training() {
    let source = r#"
model Net:
    w: Tensor = ones([3])

    fn forward(self, x: Tensor) -> Tensor:
        self.w = clamp(self.w, -0.75, 0.75)
        return x * self.w

let m = Net()
let x = arange(1.0, 4.0)
let t = ones([3]) * 2.0

train(model = m, epochs = 4):
    optimizer: SGD(lr = 0.02, momentum = 0.9)
    step(batch):
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            print(m.w.sum().item())
"#;
    prints(&BOTH_AD, source, &[2.31, 2.3448, 2.37355, 2.41275]);

    // A pruning mask: what comes of a buffer and the weight is still the
    // weight.
    let masked = r#"
model Net:
    w: Tensor = ones([3])
    mask: Buffer<[3], f32> = arange(0.0, 3.0) * 0.5
    _floor: Tensor = zeros([3])

    fn forward(self, x: Tensor) -> Tensor:
        self.w = clamp(self.w * self.mask + self._floor, 0.0, 10.0)
        return x * self.w

let m = Net()
let x = arange(1.0, 4.0)
let t = ones([3]) * 2.0

train(model = m, epochs = 4):
    optimizer: AdamW(lr = 0.1, weight_decay = 0.1)
    step(batch):
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            print(m.w.sum().item())
"#;
    prints(&BOTH_AD, masked, &[1.585, 1.27801, 1.08103, 0.94924]);
}

/// What was already right: a weight tied inside the step to one the loss reads,
/// and a snapshot the loss regularizes towards, which is not a weight.
#[test]
fn a_tie_made_in_the_step_and_a_snapshot_the_loss_reads_are_unchanged() {
    let tie = r#"
model Net:
    embed: Tensor = ones([3])
    head: Tensor = ones([3]) * 0.5

    fn forward(self, x: Tensor) -> Tensor:
        return (x * self.embed) * self.head

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])

train(model = m, epochs = 4):
    optimizer: AdamW(lr = 0.05, weight_decay = 0.1)
    step(batch):
        m.head = m.embed
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            print(m.embed.sum().item())
            print(m.head.sum().item())
"#;
    prints(
        &BOTH_AD,
        tie,
        &[2.835, 2.835, 2.67202, 2.67202, 2.51191, 2.51191, 2.35551, 2.35551],
    );

    let anchor = r#"
model Net:
    w: Tensor = ones([3])
    anchor: Tensor = zeros([3])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])
let k = 0

train(model = m, epochs = 5):
    optimizer: SGD(lr = 0.02)
    step(batch):
        let d = m.forward(x) - t
        let loss = sum(d * d)
        if k >= 2:
            let off = m.w - m.anchor
            loss = loss + sum(off * off)
    callbacks:
        on_step(step, loss):
            if k == 0:
                m.anchor = m.w.clone()
            k = k + 1
            print(m.w.sum().item())
            print(m.anchor.sum().item())
"#;
    prints(
        &BOTH_AD,
        anchor,
        &[2.44, 2.44, 2.0368, 2.44, 1.75571, 2.44, 1.55425, 2.44, 1.40577, 2.44],
    );
}

/// Sub-models that hold the trained weights can change places, or be pointed
/// at by another field: the weights go with the objects, as in PyTorch.
#[test]
fn sub_models_can_be_swapped_and_pointed_at() {
    let pointed = r#"
model Expert:
    w: Tensor = ones([3])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

model Net:
    a: Expert = Expert()
    b: Expert = Expert()
    active: Expert = Expert()

    fn forward(self, x: Tensor) -> Tensor:
        return self.active.forward(x) + self.a.forward(x) * 0.5 + self.b.forward(x) * 0.25

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])
let k = 0
m.b.w = ones([3]) * 2.0

train(model = m, epochs = 5):
    optimizer: SGD(lr = 0.01, momentum = 0.9)
    step(batch):
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            k = k + 1
            if k == 1:
                m.active = m.a
            if k == 3:
                m.active = m.b
            m.a.w = m.a.w * 0.9
            print(m.a.w.sum().item())
            print(m.b.w.sum().item())
            print(m.active.w.sum().item())
"#;
    prints(
        &BOTH_AD,
        pointed,
        &[
            2.448, 5.86, 2.448, 1.35516, 5.61896, 1.35516, 0.12726, 5.34106, 5.34106, -1.11603,
            4.40368, 4.40368, -2.25497, 3.1627, 3.1627,
        ],
    );

    let swapped = r#"
model Expert:
    w: Tensor = ones([3])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

model Net:
    a: Expert = Expert()
    b: Expert = Expert()

    fn forward(self, x: Tensor) -> Tensor:
        return self.a.forward(x) + self.b.forward(x) * 0.25

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])
let k = 0
m.b.w = ones([3]) * 2.0

train(model = m, epochs = 5):
    optimizer: SGD(lr = 0.01, momentum = 0.9)
    step(batch):
        let d = m.forward(x) - t
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            k = k + 1
            if k == 1:
                let held = m.a
                m.a = m.b
                m.b = held
                m.a.w = m.a.w * 0.5
            if k == 3:
                let held = m.a
                m.a = m.b
                m.b = held
            print(m.a.w.sum().item())
            print(m.b.w.sum().item())
"#;
    prints(
        &BOTH_AD,
        swapped,
        &[2.9475, 2.58, 2.52505, 2.12001, 1.64272, 1.89162, 1.09046, 1.29086, 0.56272, 0.7425],
    );
}

/// A callback that returns from the function leaves the block: a later one
/// starts afresh, and a model built afterwards is not taken for the old one.
#[test]
fn returning_out_of_a_callback_releases_the_model() {
    let source = r#"
from nsl.optim.sgd import sgd_step

model Net:
    w: Tensor = ones([3])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

fn fit() -> int:
    let m = Net()
    let x = arange(1.0, 4.0)
    let t = zeros([3])
    let k = 0
    train(model = m, epochs = 4):
        optimizer: SGD(lr = 0.01)
        step(batch):
            let d = m.forward(x) - t
            let loss = sum(d * d)
        callbacks:
            on_step(step, loss):
                m.w = clamp(m.w, -0.9, 0.9)
                print(m.w.sum().item())
                k = k + 1
                if k == 2:
                    return k
    return 0

print(fit())
print(fit())
let b = Net()
b.w = ones([3])
print(b.w.sum().item())
"#;
    prints(
        &BOTH_AD,
        source,
        &[2.62, 2.3824, 2.0, 2.62, 2.3824, 2.0, 3.0],
    );
}

/// Two heads used on alternate batches, both clipped: each is clipped before
/// the loss has reached it, and both have to train.
#[test]
fn a_weight_clipped_before_the_loss_first_reads_it_is_trained() {
    let in_callback = r#"
model Net:
    body: Tensor = ones([3])
    left: Tensor = ones([3])
    right: Tensor = ones([3])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.body

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])
let k = 0

train(model = m, epochs = 6):
    optimizer: SGD(lr = 0.01, momentum = 0.9)
    step(batch):
        let h = m.forward(x)
        let loss = sum(x * 0.0)
        if k % 2 == 0:
            let d = h * m.left - t
            loss = sum(d * d)
        else:
            let d = h * m.right - t
            loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            k = k + 1
            m.left = clamp(m.left, -0.9, 0.9)
            m.right = clamp(m.right, -0.9, 0.9)
            print(m.left.sum().item())
            print(m.right.sum().item())
"#;
    prints(
        &BOTH_AD,
        in_callback,
        &[
            2.62, 2.7, 2.368, 2.51284, 2.0499, 2.3444, 1.76361, 2.14672, 1.4839, 1.9688, 1.23216,
            1.7863,
        ],
    );

    let in_step = r#"
model Net:
    body: Tensor = ones([3])
    left: Tensor = ones([3])
    right: Tensor = ones([3])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.body

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])
let k = 0

train(model = m, epochs = 6):
    optimizer: SGD(lr = 0.01, momentum = 0.9)
    step(batch):
        m.left = clamp(m.left, -0.9, 0.9)
        m.right = clamp(m.right, -0.9, 0.9)
        let h = m.forward(x)
        let loss = sum(x * 0.0)
        if k % 2 == 0:
            let d = h * m.left - t
            loss = sum(d * d)
        else:
            let d = h * m.right - t
            loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            k = k + 1
            print(m.left.sum().item())
            print(m.right.sum().item())
"#;
    prints(
        &BOTH_AD,
        in_step,
        &[
            2.448, 2.7, 2.2212, 2.5014, 1.92249, 2.32267, 1.65365, 2.10599, 1.38767, 1.91099,
            1.14829, 1.71618,
        ],
    );
}

/// An average of the weights that the loss starts to read later is not an
/// update of itself alone: it stays what the program computes.
#[test]
fn a_teacher_read_after_warmup_is_not_stepped() {
    let source = r#"
model Net:
    w: Tensor = ones([3])
    ema: Tensor = ones([3]) * 0.5

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

let m = Net()
let x = arange(1.0, 4.0)
let t = zeros([3])
let k = 0

train(model = m, epochs = 6):
    optimizer: SGD(lr = 0.01, momentum = 0.9)
    step(batch):
        let d = m.forward(x) - t
        let loss = sum(d * d)
        if k >= 2:
            let off = m.w - m.ema
            loss = loss + sum(off * off)
    callbacks:
        on_step(step, loss):
            k = k + 1
            m.ema = m.ema * 0.5 + m.w * 0.5
            print(m.w.sum().item())
            print(m.ema.sum().item())
"#;
    prints(
        &BOTH_AD,
        source,
        &[
            2.72, 2.11, 2.2272, 2.1686, 1.60984, 1.88922, 0.97013, 1.42968, 0.39637, 0.91302,
            -0.04822, 0.4324,
        ],
    );
}

#[test]
fn a_distill_callback_clips_the_student() {
    let source = r#"
from nsl.optim.sgd import sgd_step

model Teacher:
    w: Tensor = ones([3]) * 0.5

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

model Student:
    w: Tensor = ones([3])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

let teacher = Teacher()
let student = Student()
let x = arange(1.0, 4.0)

distill(teacher = teacher, student = student, epochs = 4):
    optimizer: SGD(lr = 0.01, momentum = 0.9)
    step(batch):
        let target = teacher.forward(x)
        let d = student.forward(x) - target
        let loss = sum(d * d)
    callbacks:
        on_step(step, loss):
            student.w = clamp(student.w, -0.9, 0.9)
            print(student.w.sum().item())
"#;
    prints(&SOURCE_AD, source, &[2.7, 2.462, 2.16912, 1.86712]);
}

/// What cannot be copied into the parameter the optimizer steps stops the run
/// instead of leaving the weight untrained.
#[test]
fn what_cannot_be_trained_in_place_is_refused() {
    let program = |in_callback: &str| {
        format!(
            r#"
model Enc:
    w: Tensor = ones([3])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

model Net:
    enc: Enc = Enc()

    fn forward(self, x: Tensor) -> Tensor:
        return self.enc.forward(x)

let m = Net()
let x = ones([3])

train(model = m, epochs = 3):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let loss = sum(m.forward(x))
    callbacks:
        on_step(step, loss):
            {in_callback}
"#
        )
    };
    refuses(&BOTH_AD, &program("m.enc.w = ones([1])"), "cannot train `m.enc.w`");
    refuses(&BOTH_AD, &program("m.enc.w = argmax(m.enc.w, 0)"), "it has shape [3]");
    for replaced in ["m.enc = Enc()", "m = Net()"] {
        refuses(&BOTH_AD, &program(replaced), "another object than the one being trained");
    }
}

/// `--layerwise-accum` differentiates at the end of the window, with the
/// weights the window's forwards read.
#[test]
fn layerwise_accum_refuses_an_assigned_weight() {
    let fixture = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/csla_layerwise_ffn.nsl"),
    )
    .unwrap();
    let source = fixture
        .replace("CSLA_SAVE_PATH", "unused.nslm")
        .replace("model_save(m,", "print(")
        .replace(", \"unused.nslm\")", ")")
        .replace(
            "            print(loss)\n",
            "            print(loss)\n            m.norm_out = m.norm_out * 0.9\n",
        );
    assert!(source.contains("m.norm_out = m.norm_out * 0.9"), "the fixture changed");
    refuses(
        &[&["--source-ad", "--checkpoint-blocks", "--layerwise-accum"]],
        &source,
        "cannot assign the parameter `m.norm_out`",
    );
}
