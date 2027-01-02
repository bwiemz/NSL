//! Operands the runtime read without looking at them.
//!
//! * `rmsnorm` read `n` values from its weight whatever it held: a short one
//!   was read out of bounds, and a broadcast view past its single element.
//!   `layernorm` took a longer weight and ignored the rest.
//! * An integer input (the ids a `DataLoader` gives) panicked in a norm or in
//!   `dropout`, which aborts.
//! * Reading a `none` tensor back from a dict aborted: the read copies the
//!   tensor, and there was none to copy.
//! * `m.r[0]` on a `[Tensor; N]` field took the field for a list.
//! * An element of such a field that was read from another field held no
//!   reference: the next store to that field freed the tensor under it.

use std::process::{Command, Output};

fn repo_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

fn run(flags: &[&str], src: &str) -> Output {
    let dir = tempfile::tempdir().unwrap();
    let prog = dir.path().join("p.nsl");
    std::fs::write(&prog, src).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["run", "--target", "cpu"])
        .args(flags)
        .arg(&prog)
        .current_dir(dir.path())
        .env("NSL_STDLIB_PATH", repo_root().join("stdlib"))
        .output()
        .expect("spawn nsl run")
}

fn stdout_of(flags: &[&str], src: &str) -> String {
    let out = run(flags, src);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "failed:\n{src}\n{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    stdout
}

/// Every number the program prints, tensors included.
fn numbers(flags: &[&str], src: &str) -> Vec<f64> {
    stdout_of(flags, src)
        .split(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | 'e')))
        .filter_map(|t| t.parse().ok())
        .collect()
}

/// The program stops with `code` (`None`: any failure) and says `message`.
fn assert_stops(src: &str, code: Option<i32>, message: &str) {
    let out = run(&[], src);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "was not refused:\n{src}");
    if code.is_some() {
        assert_eq!(out.status.code(), code, "{src}\n{stderr}");
    }
    assert!(stderr.contains(message), "expected `{message}` for:\n{src}\ngot:\n{stderr}");
    assert!(!stderr.contains("panicked"), "{src}\n{stderr}");
}

const SHAPE_MISMATCH: Option<i32> = Some(18);
const UNSUPPORTED_DTYPE: Option<i32> = Some(17);

#[test]
fn a_norm_weight_or_bias_of_the_wrong_length_is_refused() {
    let x = "let x = tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0]])\n";
    for (call, message) in [
        ("rmsnorm(x, ones([2]), 0.00001)", "rmsnorm shape mismatch -- the weight has shape [2]"),
        ("rmsnorm(x, ones([2, 4]), 0.00001)", "rmsnorm shape mismatch -- the weight has shape [2, 4]"),
        (
            "layernorm(x, ones([2, 4]), zeros([4]), 0.00001)",
            "layernorm shape mismatch -- the weight has shape [2, 4]",
        ),
        (
            "layernorm(x, ones([4]), zeros([3]), 0.00001)",
            "layernorm shape mismatch -- the bias has shape [3]",
        ),
    ] {
        assert_stops(&format!("{x}print({call})\n"), SHAPE_MISMATCH, message);
    }
}

/// A broadcast weight holds one element. PyTorch 2.x, `w = full((1,), 2.0)
/// .expand(4)`: `rms_norm(x, [4], w)` and `layer_norm(x, [4], w, w)`.
#[test]
fn a_broadcast_norm_weight_is_read_in_index_order() {
    let got = numbers(
        &[],
        "let x = tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0]])\n\
         let w = full([1], 2.0).expand([4])\n\
         print(rmsnorm(x, w, 0.00001))\n\
         print(layernorm(x, w, w, 0.00001))\n",
    );
    let want = [
        0.730296, 1.460593, 2.190889, 2.921185, 1.99999, 1.99999, 1.99999, 1.99999, //
        -0.683271, 1.105576, 2.894424, 4.683271, 2.0, 2.0, 2.0, 2.0,
    ];
    assert_eq!(got.len(), want.len(), "{got:?}");
    for (got, want) in got.iter().zip(want) {
        assert!((got - want).abs() < 1e-5, "{got} is not {want}");
    }
}

/// The ids of a `DataLoader` batch are i32.
const IDS: &str = "let loader = DataLoader(arange(16), batch_size = 2, seq_len = 4, \
                   shuffle = false, drop_last = true)\n\
                   for batch in loader:\n\
                   \x20   let ids = batch.input_ids\n";

#[test]
fn an_integer_input_to_a_norm_or_dropout_is_refused_not_a_panic() {
    for (call, op) in [
        ("rmsnorm(ids, ids, 0.00001)", "rmsnorm"),
        ("layernorm(ids, ids, ids, 0.00001)", "layernorm"),
        ("rmsnorm(ids, ones([4]), 0.00001)", "rmsnorm"),
        ("dropout(ids, 0.5, true)", "dropout"),
    ] {
        assert_stops(
            &format!("{IDS}    print({call})\n"),
            UNSUPPORTED_DTYPE,
            &format!("{op} needs a float tensor, but its input is i32"),
        );
    }
    // Nothing is drawn outside training, so the ids pass through; `+ 0.0` is
    // the conversion the message names.
    let got = numbers(
        &[],
        &format!(
            "{IDS}    print(dropout(ids, 0.5, false))\n\
             \x20   print(rmsnorm(ids + 0.0, ones([4]), 0.00001))\n\
             \x20   break\n"
        ),
    );
    assert_eq!(got[..8], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], "{got:?}");
    assert!((got[9] - 0.534522).abs() < 1e-5, "{got:?}");
}

#[test]
fn a_none_read_back_from_a_dict_is_still_none() {
    let source = r#"model M:
    w: Tensor = none

let m = M()
let d = {"a": ones([2])}
d["b"] = m.w
let by_key = d["b"]
let by_member = d.b
print(by_key == none, by_member == none, d["a"] != none)
let typed: Dict<str, Tensor> = {}
typed["b"] = m.w
for i in range(3):
    let y = typed["b"]
    print(y == none)
"#;
    assert_eq!(stdout_of(&[], source), "true true true\ntrue\ntrue\ntrue\n");
    assert_stops(
        "model M:\n    w: Tensor = none\nlet m = M()\nlet d = {\"a\": ones([2])}\n\
         d[\"b\"] = m.w\nprint(d[\"b\"] + 1.0)\n",
        None,
        "the value is `none`",
    );
}

#[test]
fn a_tensor_array_field_is_indexed_looped_over_and_measured() {
    let source = r#"model M:
    r: [Tensor; 2] = [ones([2]), full([2], 3.0)]
    param p: [Tensor; 2] = zeros([2])

    fn first(self) -> Tensor:
        return self.r[0]

    fn pick(self, c: bool) -> Tensor:
        let t = self.r[0] if c else self.r[1]
        return t

fn second(m: M) -> Tensor:
    return m.r[1]

fn round(m: M, step: int) -> float:
    let a = m.first()
    let b = second(m)
    let c = m.pick(step % 2 == 0)
    let d = {"k": m.r[0]}
    d["k"] = m.r[1]
    let l = [ones([2])]
    l.append(m.r[0])
    let total = float(sum(a) + sum(b) + sum(c) + sum(d["k"]) + sum(l[1]))
    for t in m.r:
        let u = t
        t = t * 2.0
        total += float(sum(u) + sum(t))
    let doubled = [t * 2.0 for t in m.r]
    return total + float(sum(doubled[1]))

let m = M()
let total = 0.0
for step in range(40):
    total += round(m, step)
print(total, len(m.r), len(m.p))
print(m.r[0])
print(m.r[1])
m.r[1][0] = 5.0
let i = 1
print(m.r[i])
"#;
    // Each round: a 2, b 6, c 2 or 6, d 6, l 2, the loop 24, doubled 12.
    assert_eq!(
        stdout_of(&[], source),
        "2240 2 2\ntensor([1.0, 1.0])\ntensor([3.0, 3.0])\ntensor([5.0, 3.0])\n"
    );
}

/// Each source field is stored to before and after it is tied. The written-out
/// form, one untyped slot, is initialized the same way.
#[test]
fn a_tensor_array_element_keeps_what_it_read_from_a_field() {
    let source = r#"model Leaf:
    w: Tensor = ones([2])

model Net:
    w: Tensor = ones([2])
    sub: Leaf = Leaf()

struct S:
    w: Tensor

model Tied(net: Net, s: S):
    a: [Tensor; 1] = [net.w]
    b: [Tensor; 2] = net.w
    param p: [Tensor; 1] = [s.w]
    buffer f: [Tensor; 1] = [net.sub.w]
    one: [Tensor<[2], f32>; 1] = net.w

let net = Net()
let s = S(ones([2]))
net.w = full([2], 3.0)
net.sub.w = full([2], 4.0)
s.w = full([2], 5.0)
let m = Tied(net, s)
net.w = full([2], 8.0)
net.sub.w = full([2], 8.0)
s.w = full([2], 8.0)
for i in range(3):
    let other: Tensor = full([2], 9.0)
    print(sum(other))
print(m.a[0])
print(m.b[0])
print(m.b[1])
print(m.p[0])
print(m.f[0])
let one: Tensor = m.one
print(one)
"#;
    assert_eq!(
        stdout_of(&[], source),
        "18.0\n18.0\n18.0\ntensor([3.0, 3.0])\ntensor([3.0, 3.0])\ntensor([3.0, 3.0])\n\
         tensor([5.0, 5.0])\ntensor([4.0, 4.0])\ntensor([3.0, 3.0])\n"
    );
}

/// As for a scalar field, what an element's initializer reads is held while
/// the rest of it runs, here a call that stores to the field just read.
#[test]
fn an_array_element_initializer_holds_what_it_reads() {
    let source = r#"model Net:
    w: Tensor = ones([2])

    fn bump(self) -> float:
        self.w = self.w * 2.0
        return 1.0

fn add(t: Tensor, s: float) -> Tensor:
    return t + s

model M(net: Net):
    a: [Tensor; 1] = [add(net.w, net.bump())]
    b: [Tensor; 2] = add(net.w, net.bump())

let net = Net()
net.w = full([2], 3.0)
let m = M(net)
print(m.a[0])
print(m.b[0])
print(m.b[1])
"#;
    assert_eq!(
        stdout_of(&[], source),
        "tensor([4.0, 4.0])\ntensor([7.0, 7.0])\ntensor([13.0, 13.0])\n"
    );
}

/// A written-out element type makes no tensor array: the field is one untyped
/// slot, which programs use to hold a list.
#[test]
fn a_field_with_a_written_out_element_type_still_holds_a_list() {
    let source = r#"fn make() -> list<Tensor>:
    return [ones([2]), ones([2]) * 2.0]

model M:
    cache: [Tensor<[2], f32>; 2]
    r: [Tensor<[2], f32>; 2] = make()
    one: [Tensor<[2], f32>; 2] = full([2], 4.0)

    fn step(self, x: Tensor) -> Tensor:
        self.cache = [x, x * 2.0]
        let out: Tensor = self.cache[0] + self.cache[1]
        return out

    fn second(self) -> Tensor:
        let t: Tensor = self.r[1]
        return t

    fn scale(self, x: Tensor) -> Tensor:
        return x * self.one

let m = M()
print(m.step(ones([2])))
print(m.step(ones([2]) * 2.0))
print(m.second())
print(m.scale(ones([2])))
"#;
    assert_eq!(
        stdout_of(&[], source),
        "tensor([3.0, 3.0])\ntensor([6.0, 6.0])\ntensor([2.0, 2.0])\ntensor([4.0, 4.0])\n"
    );
}

/// The optimizer never updates a `Buffer`, so an array of them is no reason to
/// refuse to train the model, or to save and load its parameters.
#[test]
fn a_buffer_array_field_does_not_stop_training_or_saving() {
    for (element, read) in [("Tensor", " * self.masks[1]"), ("Tensor<[4], f32>", "")] {
        let source = format!(
            r#"model M:
    param w: Tensor = ones([4])
    buffer masks: [{element}; 2] = ones([4])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w{read}

let m = M()
train(model = m, epochs = 2):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let loss = mean(m.forward(ones([4])) * m.forward(ones([4])))
print(m.w)
model_save(m, "m.nslm")
let n = M()
model_load(n, "m.nslm")
print(n.w)
"#
        );
        for flags in [&[][..], &["--source-ad"]] {
            // Two steps of w - 0.1 * 2 * w / 4, from 1.
            assert_eq!(
                numbers(flags, &source),
                [0.9025; 8],
                "{element} {flags:?}"
            );
        }
    }
}

/// PyTorch's gradients of the same function, `x = full((2,), 1.5)`.
#[test]
fn gradients_pass_through_a_tensor_array_field() {
    let source = r#"model Blk:
    r: [Tensor; 2] = [full([2], 2.0), full([2], 3.0)]

model M:
    blocks: [Blk; 1] = Blk()
    w: Tensor = full([2], 5.0)

    fn forward(self, x: Tensor) -> Tensor:
        let out = x * self.blocks[0].r[0]
        for t in self.blocks[0].r:
            out = out + x * t
        return out * self.w + self.blocks[0].r[1]

let m = M()
let x = full([2], 1.5)
let (loss, dx) = grad(x):
    sum(m.forward(x))
print(loss)
print(dx)
let (l2, dw) = grad(m.w):
    sum(m.forward(x))
print(dw)
let (l3, dr) = grad(m.blocks[0].r[0]):
    sum(m.forward(x))
print(dr)
"#;
    for flags in [&[][..], &["--source-ad"]] {
        assert_eq!(
            numbers(flags, source),
            [111.0, 35.0, 35.0, 10.5, 10.5, 15.0, 15.0],
            "{flags:?}"
        );
    }
}

#[test]
fn what_a_tensor_array_field_does_not_support_is_refused() {
    let model = "model M:\n    r: [Tensor; 2] = ones([2])\n\
                 \x20   w: Tensor = ones([2])\n\
                 \x20   fn forward(self, x: Tensor) -> Tensor:\n\
                 \x20       return x * self.r[0] + self.w\n\
                 let m = M()\n";
    let train = "let loader = DataLoader(arange(16), batch_size = 2, seq_len = 2)\n\
                 train(model = m, epochs = 1):\n\
                 \x20   optimizer: SGD(lr = 0.1)\n\
                 \x20   step(batch):\n\
                 \x20       let loss = sum(m(ones([2])))\n";
    for (rest, message) in [
        ("m.r[0] = zeros([2])\n", "an element of a `[Tensor; N]` field cannot be assigned"),
        ("m.r = zeros([2])\n", "type mismatch"),
        ("print(m.r)\n", "cannot be printed as a whole"),
        ("print(m.r[0:1])\n", "a tensor array is read by one index"),
        ("print(m.r[2])\n", "index 2 is out of range"),
        ("let i = 2\nprint(m.r[i])\n", "tensor array index out of range"),
        ("model_save(m, \"m.nslm\")\n", "model_save(): `M.r` is a `[Tensor; N]` field"),
        ("model_load(m, \"m.nslm\")\n", "model_load(): `M.r` is a `[Tensor; N]` field"),
        (train, "train(): `M.r` is a `[Tensor; N]` field"),
    ] {
        assert_stops(&format!("{model}{rest}"), None, message);
    }
    assert_stops(
        "model M:\n    r: [Tensor; 2] = [ones([2])]\nlet m = M()\n",
        None,
        "field `r` holds 2 tensors; this list has 1",
    );
    assert_stops(
        "model M:\n    r: [Tensor; 2] = 1.0\nlet m = M()\n",
        None,
        "an element of field `r` must be a tensor, found float",
    );
    // A `buffer` modifier marks a field that holds no parameters, as for a list.
    stdout_of(&[], &format!("{}model_save(m, \"m.nslm\")\n", model.replace(" r:", " buffer _r:").replace("self.r", "self._r")));
}

/// A parameter with no type was given the address of the field's slots, and
/// its body read that as a tensor's or a list's.
#[test]
fn a_tensor_array_field_is_not_an_argument() {
    let model = "model M:\n    r: [Tensor; 2] = ones([2])\n\
                 fn f(x) -> Tensor:\n    return x + 1.0\n\
                 fn g(x: [Tensor; 2]) -> Tensor:\n    return x[1]\n\
                 model K:\n    s: int = 0\n\
                 \x20   fn go(self, x) -> Tensor:\n        return x + 1.0\n\
                 let m = M()\nlet k = K()\nlet h = |x| x + 1.0\n";
    for call in ["f(m.r)", "m.r |> f", "g(m.r)", "k.go(m.r)", "h(m.r)"] {
        assert_stops(
            &format!("{model}print({call})\n"),
            None,
            "a model's field that no parameter can take",
        );
    }
    // The model itself and an element of the field still are.
    let source = format!("{model}fn e(m: M) -> Tensor:\n    return m.r[0]\nprint(e(m))\nprint(f(m.r[1]))\n");
    assert_eq!(stdout_of(&[], &source), "tensor([1.0, 1.0])\ntensor([2.0, 2.0])\n");
}
