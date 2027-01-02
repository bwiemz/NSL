//! A `train`, `grad` or `distill` block keeps only what it names: the other
//! lists, dicts, strings and structs of its function are still released, and
//! whatever else holds one of their tensors can still read it.
//!
//! As in `field_store_leak_gate`, the memory test runs under an address-space
//! limit that it can only meet when the tensors are freed.

use std::path::Path;
use std::process::{Command, Output};

fn nsl(dir: &Path, source: &str, args: &[&str]) -> Output {
    let program = dir.join("program.nsl");
    std::fs::write(&program, source).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .arg(&program)
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"))
        // Freed memory is overwritten, so a tensor freed too early shows.
        .env("MALLOC_PERTURB_", "165")
        .output()
        .unwrap()
}

const BOTH_AD: [&[&str]; 2] = [&[], &["--source-ad"]];

#[track_caller]
fn prints(source: &str, expected: &str) {
    for flags in BOTH_AD {
        let dir = tempfile::tempdir().unwrap();
        let out = nsl(dir.path(), source, &[&["run"], flags].concat());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "{flags:?}: {:?}\n{stdout}\n{}\nprogram:\n{source}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        let lines: Vec<&str> = stdout.split_whitespace().collect();
        let wanted: Vec<&str> = expected.split_whitespace().collect();
        assert_eq!(lines, wanted, "{flags:?} program:\n{source}");
    }
}

/// Build `source` and run it with 150 MB of address space, on one thread and
/// one allocator arena.
#[cfg(target_os = "linux")]
#[track_caller]
fn runs_in_150_mb(source: &str) {
    for flags in BOTH_AD {
        let dir = tempfile::tempdir().unwrap();
        let program = dir.path().join("prog");
        let args = [&["build", "-o", program.to_str().unwrap()], flags].concat();
        let out = nsl(dir.path(), source, &args);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let out = Command::new("sh")
            .arg("-c")
            .arg("ulimit -v 150000; exec ./prog")
            .current_dir(dir.path())
            .env("MALLOC_ARENA_MAX", "1")
            .env("NSL_CPU_THREADS", "1")
            .output()
            .unwrap();
        assert!(
            out.status.success() && out.stdout.ends_with(b"done\n"),
            "{flags:?}: {:?}\n{}\nprogram:\n{source}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// Each case builds its holder `h` from the list `xs = [s]`, then rebinds `s`,
/// `xs[0]` and `xs`, takes the memory they freed again and returns what `read`
/// finds in `h`. Each function also holds a `grad` block that names none of
/// them, so its lists are released.
#[track_caller]
fn holders_keep_their_tensor(prelude: &str, cases: &[(&str, &str)]) {
    let mut source = prelude.to_string();
    let mut calls = "let w = full([4], 1.0)\n".to_string();
    for (i, (build, read)) in cases.iter().enumerate() {
        source += &format!(
            "fn case{i}(w: Tensor):\n    let s = ones([4])\n    let xs = [s]\n{build}    \
             s = zeros([4])\n    xs[0] = full([4], 2.0)\n    xs = [full([4], 3.0)]\n    \
             let junk = full([4], 99.0)\n    let (l, g) = grad(w):\n        (w * w).sum()\n    \
             print({read}.sum().item())\n    print(junk.sum().item())\n    \
             print(xs[0].sum().item())\n    print(g.sum().item())\n\n"
        );
        calls += &format!("case{i}(w)\n");
    }
    prints(&(source + &calls), &"4 396 12 8 ".repeat(cases.len()));
}

/// 4 MB tensors, 60 times over in each part: 240 MB for any that frees nothing.
#[test]
#[cfg(target_os = "linux")]
fn a_block_keeps_only_the_containers_it_names() {
    runs_in_150_mb(
        r#"from nsl.nn.losses import mse_loss

model Net:
    w: Tensor = ones([4, 4]) * 0.5

    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

let w = ones([4])
let u = ones([1000, 1000])

# A list built in the loop that holds the block.
let t0 = 0.0
for i in range(60):
    let d = [u * 2.0]
    let (l, g) = grad(w):
        (w * w).sum()
    t0 = t0 + d[0].sum().item() + l.item()
print(t0)

# A hand-written step, its containers not named by its block.
fn step(w: Tensor, u: Tensor) -> float:
    let parts = [u * 2.0, u * 3.0]
    let name = "s" + str(parts.len())
    let seen = {"a": name}
    let (l, g) = grad(w):
        (w * w).sum()
    return l.item() + parts[0].sum().item()

let t1 = 0.0
for i in range(60):
    t1 = t1 + step(w, u)
print(t1)

# A dict `topk` made, beside a block.
let v = ones([1000000])
let t2 = 0.0
for i in range(60):
    let r = topk(v, 500000)
    let (l, g) = grad(w):
        (w * w).sum()
    t2 = t2 + r["values"].sum().item()
print(t2)

# A list rebuilt around a `train` block that names none of it.
let m = Net()
let x = ones([2, 4])
let y = zeros([2, 4])
for round in range(60):
    let d = [u * 2.0]
    train(model = m, epochs = 1):
        optimizer: SGD(lr = 0.0)
        step(batch):
            let loss = mse_loss(m.forward(x), y)
    print(d[0].sum().item())
print("done")
"#,
    );
}

#[test]
fn what_takes_an_element_of_a_list_beside_a_block_keeps_it() {
    holders_keep_their_tensor(
        "struct Box:\n    t: Tensor\n\n\
         fn yes(t: Tensor) -> bool:\n    return true\n\n\
         fn zero(t: Tensor) -> float:\n    return 0.0\n\n\
         fn same(v: Tensor) -> Tensor:\n    return v\n\n\
         fn into_dict(d: Dict<str, Tensor>, v: Tensor):\n    d[\"k\"] = v\n\n\
         fn into_list(store: List<Tensor>, v: Tensor):\n    store.append(v)\n\n\
         fn wrap(v: Tensor) -> Box:\n    return Box(t=v)\n\n\
         fn wrap_list(v: Tensor) -> List<Tensor>:\n    return [v]\n\n",
        &[
            ("    let h = reversed(xs)\n", "h[0]"),
            ("    let h = xs[0:1]\n", "h[0]"),
            ("    let h = sorted(xs, key=zero)\n", "h[0]"),
            ("    let h = filter(yes, xs)\n", "h[0]"),
            ("    let h = zip(xs, xs)\n", "h[0][0]"),
            ("    let h = enumerate(xs)\n", "h[0][1]"),
            ("    let h = Box(t=xs[0])\n", "h.t"),
            ("    let h = same(xs[0])\n", "h"),
            ("    let h: Dict<str, Tensor> = {\"j\": s * 0.0}\n    into_dict(h, xs[0])\n", "h[\"k\"]"),
            ("    let h = [s * 0.0]\n    into_list(h, xs[0])\n", "h[1]"),
            ("    let h = wrap(xs[0])\n", "h.t"),
            ("    let h = wrap_list(xs[0])\n", "h[0]"),
            ("    let t = xs[0]\n    let h = {\"k\": t}\n", "h[\"k\"]"),
            ("    let t = xs[0]\n    let h = Box(t=t)\n", "h.t"),
            ("    let t = xs[0]\n    let h = (t, 1)\n", "h[0]"),
        ],
    );
}

/// Each step stores a new tensor over the last, which `old` and `history`
/// still hold, whether or not the block reads the list.
#[test]
fn a_tensor_replaced_in_a_list_is_kept_by_what_read_it() {
    prints(
        r#"fn read(w: Tensor):
    let p = [full([4], 1.0)]
    let history = [full([4], 0.0)]
    let old = p[0]
    for i in range(3):
        let (l, g) = grad(w):
            (w * p[0]).sum()
        p[0] = p[0] - g * 0.5
        history.append(p[0])
    let junk = full([4], 99.0)
    print(old.sum().item())
    for h in history:
        print(h.sum().item())
    print(junk.sum().item())

fn unread(w: Tensor):
    let p = [full([4], 1.0)]
    let history = [full([4], 0.0)]
    let old = p[0]
    for i in range(3):
        let (l, g) = grad(w):
            (w * 2.0).sum()
        p[0] = p[0] - g * 0.25
        history.append(p[0])
    let junk = full([4], 99.0)
    print(old.sum().item())
    for h in history:
        print(h.sum().item())
    print(junk.sum().item())

let w = full([4], 1.0)
read(w)
unread(w)
"#,
        "4 0 2 1 0.5 396 4 0 2 0 -2 396",
    );
}

/// The tape of a caller's `grad` block is open while the elements it recorded
/// are replaced.
#[test]
fn a_list_replaced_under_a_callers_grad_block_gives_the_same_gradient() {
    prints(
        r#"fn inner(x: Tensor) -> Tensor:
    let xs = [x * 2.0, x * 3.0]
    let y = (xs[0] * xs[1]).sum() + xs[0].sum()
    xs[0] = x * 100.0
    xs[1] = x * 200.0
    let junk = x.clone() * 777.0
    return y

fn run():
    let w = full([4], 1.0)
    let (l, g) = grad(w):
        inner(w)
    print(l.item())
    print(g.sum().item())

run()
"#,
        "32 56",
    );
}
