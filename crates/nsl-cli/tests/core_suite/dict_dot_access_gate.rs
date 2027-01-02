//! `d.k` of a dict means `d["k"]`. It used to hand back the slot as it is
//! stored, so a float read as its bits (`d.lr` printed 4602678819172646912,
//! and the gradient through it was that large), and a bool or an `int32` that
//! was passed on failed to compile. `d.k = v` and `d.k += v` were refused.

use std::path::Path;
use std::process::Command;

/// Run `source` and compare what it prints.
#[track_caller]
fn prints(flags: &[&str], source: &str, expected: &str) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("main.nsl"), source).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .arg("run")
        .args(flags)
        .arg("main.nsl")
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        // Freed memory is overwritten at once.
        .env("MALLOC_PERTURB_", "165")
        .current_dir(dir.path())
        .output()
        .expect("spawn nsl");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{flags:?}: {:?}\n{stdout}\n{stderr}", out.status);
    assert_eq!(stdout.trim_end(), expected, "{flags:?}\n{stderr}");
}

#[test]
fn a_float_read_by_name_is_the_float() {
    prints(
        &[],
        r#"fn half(x: float) -> float:
    return x / 2.0

fn rate(d: Dict<str, float>) -> float:
    return d.lr

fn main():
    let d: Dict<str, float> = {"lr": 0.5, "wd": 0.25}
    print(d.lr)
    let x = d.lr
    print(x + 1.0, d.lr + d.wd, -d.lr)
    print(d.lr == 0.5, d.lr > d.wd, d.wd >= d.lr)
    print(f"lr={d.lr} wd={d.wd:.3f}")
    print(half(d.lr), rate(d))
    print([d.lr, d.wd])
    let nested: Dict<str, Dict<str, float>> = {"o": {"i": 2.5}}
    print(nested.o.i, nested["o"].i, nested.o["i"])
    let rows = [{"a": 1.5}, {"a": 3.5}]
    for row in rows:
        print(row.a)
    print(rows[0].a + rows[1].a)
    let e = {}
    e["k"] = 0.75
    print(e.k)

main()
"#,
        "0.5\n\
         1.5 0.75 -0.5\n\
         true true false\n\
         lr=0.5 wd=0.250\n\
         0.25 0.5\n\
         [0.5, 0.25]\n\
         2.5 2.5 2.5\n\
         1.5\n\
         3.5\n\
         5\n\
         0.75",
    );
}

#[test]
fn a_bool_or_a_narrow_number_read_by_name_has_its_own_width() {
    prints(
        &[],
        r#"fn word(x: bool) -> str:
    if x:
        return "yes"
    return "no"

fn after(x: int32) -> int32:
    return x + 1

fn twice(x: f32) -> f32:
    return x * 2.0

fn main():
    let b: Dict<str, bool> = {"on": true, "off": false}
    print(b.on, b.off)
    print(b.on and b.off, not b.off, b.on == b.off)
    if b.off:
        print("off")
    elif b.on:
        print("on")
    print(word(b.on), f"{b.off}", [b.on, b.off], 1 if b.on else 2)
    let i: Dict<str, int32> = {"n": 7}
    print(i.n, after(i.n), i.n * 2, i.n == 7)
    let f: Dict<str, f32> = {"n": 1.5}
    print(f.n, twice(f.n), f.n > 1.0)

main()
"#,
        "true false\n\
         false true false\n\
         on\n\
         yes false [true, false] 1\n\
         7 8 14 true\n\
         1.5 3 true",
    );
}

#[test]
fn assigning_by_name_stores_into_the_dict() {
    prints(
        &[],
        r#"struct Run:
    opts: Dict<str, float>

fn bump(d: Dict<str, float>):
    d.lr += 1.0

fn main():
    let d: Dict<str, float> = {"lr": 0.5}
    d.lr = 2
    print(d.lr, d["lr"])
    d.lr += 1.5
    d.lr -= 0.5
    d.lr *= 4.0
    d.lr /= 8.0
    bump(d)
    print(d.lr)
    for i in range(4):
        d.lr += 0.25
    d.fresh = 0.125
    print(d["lr"], d["fresh"])
    let nested: Dict<str, Dict<str, float>> = {"o": {"i": 2.5}}
    nested.o.i += 1.0
    nested["o"].i *= 2.0
    print(nested["o"]["i"])
    let run = Run(opts={"lr": 0.5})
    run.opts.lr += 0.25
    print(run.opts["lr"])
    let n: Dict<str, int> = {"n": 17}
    n.n += 4
    n.n //= 2
    n.n %= 7
    print(n["n"])
    let narrow: Dict<str, int32> = {"n": 1}
    narrow.n += 2
    print(narrow["n"])
    let flags: Dict<str, bool> = {"on": false}
    flags.on = true
    print(flags["on"])
    let s: Dict<str, str> = {"name": "a"}
    s.name += "b"
    print(s["name"])
    let e = {}
    e.k = 1.5
    e.k += 1.0
    print(e.k)

main()
"#,
        "2 2\n\
         2.5\n\
         3.5 0.125\n\
         7\n\
         0.75\n\
         3\n\
         3\n\
         true\n\
         ab\n\
         2.5",
    );
}

/// A store by name releases and keeps tensors as a store by key does.
#[test]
fn a_tensor_stored_by_name_keeps_what_was_read_before() {
    prints(
        &[],
        r#"fn churn() -> float:
    let t = 0.0
    for i in range(20):
        let a = ones([4]) * 9.0
        t = t + a.sum().item()
    return t

fn f() -> Tensor:
    let d = {"k": ones([2]) * 1.0}
    let a = d.k
    d.k = ones([2]) * 2.0
    let b = d.k
    d.k += ones([2])
    print(churn())
    print(a)
    print(b)
    return d.k

fn main():
    print(f())

main()
"#,
        "720\n\
         tensor([1.0, 1.0])\n\
         tensor([2.0, 2.0])\n\
         tensor([3.0, 3.0])",
    );
}

/// Source AD reads only tensors out of a dict; a block that reads a number
/// there is the tape's. An `f32` went into the graph as a tensor and crashed.
#[test]
fn a_grad_block_reads_a_number_by_name() {
    let source = r#"fn scaled(x: Tensor, cfg: Dict<str, float>) -> Tensor:
    return x * cfg.scale

model M:
    w: Tensor = full([2], 2.0)

    fn forward(self, x: Tensor, cfg: Dict<str, f32>) -> Tensor:
        let s = cfg.k * 2.0
        return x * self.w * s

fn main():
    let d: Dict<str, float> = {"lr": 0.5, "scale": 3.0}
    let x = ones([2])
    let (l1, g1) = grad(x):
        let loss = sum(x * d.lr)
        loss
    print(g1)
    let (l2, g2) = grad(x):
        let loss = sum(scaled(x, d))
        loss
    print(g2)
    let m = M()
    let cfg: Dict<str, f32> = {"k": 3.0}
    let (l3, g3) = grad(m.w):
        let loss = sum(m.forward(x, cfg))
        loss
    print(g3)

main()
"#;
    let expected = "tensor([0.5, 0.5])\ntensor([3.0, 3.0])\ntensor([6.0, 6.0])";
    for flags in [&[] as &[&str], &["--source-ad"]] {
        prints(flags, source, expected);
    }
}

/// A list or str position is an `i64` to the runtime. An `int32`, `int16` or
/// `uint8` one, read by name, by key or from a local, failed to compile.
#[test]
fn a_narrow_number_slices_and_indexes() {
    prints(
        &[],
        r#"fn head(s: str, cfg: Dict<str, uint8>) -> str:
    return s[0:cfg.width]

fn main():
    let xs = [10, 20, 30, 40]
    let i: Dict<str, int32> = {"n": 2}
    print(xs[i.n:], xs[:i["n"]], xs[::i.n], xs[i.n:i.n + 1], xs[i.n])
    print("abcdef"[i.n], "abcdef"[i.n:], "abcdef"[:i["n"]], "abcdef"[::i.n])
    let h: Dict<str, int16> = {"one": 1, "back": -1}
    print("abc"[h.one], "abc"[h.back], xs[h.back:], xs[::h.back])
    let u: Dict<str, uint8> = {"width": 3}
    print(head("abcdef", u), "abcdef"[u.width])
    # A `uint8` over 127 is a position from the start, not from the end.
    let wide: Dict<str, uint8> = {"n": 200}
    let long = [k for k in range(300)]
    print(len(long[wide.n:]), len(long[:wide["n"]]), len(("a" * 300)[wide.n:]))
    let k: int32 = 1
    print(xs[k:], "abc"[k], "abc"[:k])

main()
"#,
        "[30, 40] [10, 20] [10, 30] [30] 30\n\
         c cdef ab ace\n\
         b c [40] [40, 30, 20, 10]\n\
         abc d\n\
         100 200 100\n\
         [20, 30, 40] b a",
    );
}

/// `d.k = v` says what a dict holds as `d["k"] = v` does: without it a dict
/// built by name could not be returned or passed where its type is written.
#[test]
fn a_store_by_name_says_what_the_dict_holds() {
    prints(
        &[],
        r#"struct Run:
    opts: Dict<str, int>

fn config() -> Dict<str, float>:
    let c = {}
    c.lr = 0.5
    c.wd = 0.25
    return c

fn rate(c: Dict<str, float>) -> float:
    return c.lr

fn main():
    let made = config()
    print(made.lr, made["wd"])
    let c = {}
    c.lr = 2.5
    print(rate(c))
    let n = {}
    n.n = 3
    let run = Run(opts=n)
    print(run.opts.n)
    let all: List<Dict<str, int>> = []
    let row = {}
    row.n = 4
    all.append(row)
    print(all[0].n)
    let e = {}
    e.xs = [2.5, 1.5]
    print(sorted(e.xs), map(|v| v * 2.0, e.xs))

main()
"#,
        "0.5 0.25\n\
         2.5\n\
         3\n\
         4\n\
         [1.5, 2.5] [5, 3]",
    );
}

/// Build `source` and run it with 150 MB of address space. One thread and one
/// allocator arena keep the baseline far below that on any machine.
#[cfg(target_os = "linux")]
fn runs_in_150_mb(source: &str) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("main.nsl"), source).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["build", "main.nsl", "-o", "prog"])
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .current_dir(dir.path())
        .output()
        .expect("spawn nsl");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let out = Command::new("sh")
        .arg("-c")
        .arg("ulimit -v 150000; exec ./prog")
        .current_dir(dir.path())
        .env("MALLOC_ARENA_MAX", "1")
        .env("NSL_CPU_THREADS", "1")
        .output()
        .expect("spawn the program");
    assert!(
        out.status.success() && out.stdout.ends_with(b"done\n"),
        "{:?}\n{}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// A read by name took the dict's reference to the tensor for good, so a store
/// over the entry released nothing: 500 MB for either dict here.
#[test]
#[cfg(target_os = "linux")]
fn a_tensor_updated_by_name_does_not_pile_up() {
    runs_in_150_mb(
        r#"fn main():
    let d: Dict<str, Tensor> = {"w": zeros([262144])}
    let g = ones([262144])
    for i in range(500):
        d.w = d.w + g
    print(d.w.sum().item())
    let e = {"w": zeros([262144])}
    for i in range(500):
        let total = e.w.sum()
        e["w"] = g * 2.0
    print(e.w.sum().item())
    print("done")

main()
"#,
    );
}

/// The dict releases what a store replaces, so each holder of a tensor read by
/// name needs a reference or a copy of its own.
#[test]
fn a_tensor_read_by_name_outlives_the_entry() {
    prints(
        &[],
        r#"struct Box:
    t: Tensor

model Keep:
    t: Tensor = zeros([2])

    fn set(self, d: Dict<str, Tensor>):
        self.t = d.w

fn churn() -> float:
    let t = 0.0
    for i in range(20):
        let a = ones([2]) * 9.0
        t = t + a.sum().item()
    return t

fn swap(d: Dict<str, Tensor>) -> Tensor:
    d.w = d.w * 10.0
    return ones([2])

fn take(d: Dict<str, Tensor>) -> Tensor:
    return d.w

fn make() -> Tensor:
    let d: Dict<str, Tensor> = {"w": full([2], 4.0)}
    d.w = d.w + 1.0
    return d.w

fn pair(d: Dict<str, Tensor>) -> (Tensor, Tensor):
    return (d.w, d.w.T)

fn main():
    let d: Dict<str, Tensor> = {"w": full([2], 1.0)}
    d.w = d.w + 0.0
    let a = d.w
    let xs = [d.w]
    let ys = []
    ys.append(d.w)
    let b = Box(t=d.w)
    let t = take(d)
    let (p, q) = pair(d)
    let e: Dict<str, Tensor> = {"x": d.w}
    e.y = d.w
    let m = Keep()
    m.set(d)
    let f = |v: int| d.w * 3.0
    d.w = d.w + 1.0
    # The left side is read before the call stores over it.
    print(d.w + swap(d))
    print(d.w)
    let n = d.w + d.w
    d.w = d.w + d.w
    d.w += d.w
    d.w = -d.w
    d.w = d.w
    d.w = d.w if d.w.sum().item() < 0.0 else d.w * 2.0
    let s = d.w.sum()
    let h = d.w.T
    let i = d.w.reshape([2, 1])
    d.w = d.w * d.w + ones([1])
    for k in range(4):
        d.w = d.w * 0.5
        d.w = d.w + d.w
    print(churn())
    print(a, xs[0], ys[0], b.t, t, p, q)
    print(e.x, e.y, m.t)
    print(f(0))
    print(make())
    print(n, d.w, s, h, i)
    let g = {"w": ones([2])}
    for k in range(3):
        g.w = g.w * 2.0
        let held = g.w
        g.w = held + held
        print(held, g.w)
    for k in range(3):
        let r = {"w": ones([2])}
        r.w = r.w * 3.0
        xs.append(r.w)
    print(churn())
    print(xs)

main()
"#,
        "tensor([3.0, 3.0])\n\
         tensor([20.0, 20.0])\n\
         360\n\
         tensor([1.0, 1.0]) tensor([1.0, 1.0]) tensor([1.0, 1.0]) tensor([1.0, 1.0]) tensor([1.0, 1.0]) tensor([1.0, 1.0]) tensor([1.0, 1.0])\n\
         tensor([1.0, 1.0]) tensor([1.0, 1.0]) tensor([1.0, 1.0])\n\
         tensor([19203.0, 19203.0])\n\
         tensor([5.0, 5.0])\n\
         tensor([40.0, 40.0]) tensor([6401.0, 6401.0]) -160.0 tensor([-80.0, -80.0]) tensor([[-80.0], [-80.0]])\n\
         tensor([2.0, 2.0]) tensor([4.0, 4.0])\n\
         tensor([8.0, 8.0]) tensor([16.0, 16.0])\n\
         tensor([32.0, 32.0]) tensor([64.0, 64.0])\n\
         360\n\
         [tensor([1.0, 1.0]), tensor([3.0, 3.0]), tensor([3.0, 3.0]), tensor([3.0, 3.0])]",
    );
}

/// A `grad` block records the read as a copy of the stored tensor. A store
/// over the entry while the tape is open, here by a function the block calls,
/// releases that tensor only when the tape is done.
#[test]
fn a_grad_block_reads_a_tensor_by_name_that_is_stored_over() {
    let source = r#"fn bump(d: Dict<str, Tensor>, x: Tensor) -> Tensor:
    let old = d.w * x
    d.w = full([2], 9.0)
    d.w = d.w + 0.0
    return old

fn churn() -> float:
    let t = 0.0
    for i in range(20):
        let a = ones([2]) * 7.0
        t = t + a.sum().item()
    return t

fn main():
    let d: Dict<str, Tensor> = {"w": full([2], 2.0)}
    d.w = d.w + 0.0
    let x = ones([2])
    let (l1, g1) = grad(x):
        let y = bump(d, x)
        let c = churn()
        let loss = sum(y * d.w)
        loss
    print(l1, g1, d.w)
    let (l2, g2) = grad(x):
        let s = d.w * x
        let loss = sum(s * d.w + d.w)
        loss
    print(l2, g2, d.w)
    let (l3, g3) = grad(d.w):
        let loss = sum(d.w * d.w)
        loss
    d.w = d.w + g3
    print(l3, g3, d.w)

main()
"#;
    let expected = "36.0 tensor([18.0, 18.0]) tensor([9.0, 9.0])\n\
                    180.0 tensor([81.0, 81.0]) tensor([9.0, 9.0])\n\
                    162.0 tensor([18.0, 18.0]) tensor([27.0, 27.0])";
    for flags in [&[] as &[&str], &["--source-ad"]] {
        prints(flags, source, expected);
    }
}

/// A train step stores into a dict by name and reads it back, with the batch's
/// fields read by name as well.
#[test]
fn a_train_step_reads_and_stores_by_name() {
    prints(
        &[],
        r#"model M:
    w: Tensor = full([8], 0.5)

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

let m = M()
let cache: Dict<str, Tensor> = {"last": zeros([8]), "scale": full([8], 2.0)}
cache.scale = cache.scale * 1.0
let loader = DataLoader(arange(64), batch_size=2, seq_len=8, shuffle=false, drop_last=true)

train(model=m, epochs=2):
    optimizer: SGD(lr=0.001)
    data:
        source = loader
    step(batch):
        let x = batch.input_ids * 0.01
        cache.last = x
        cache.scale = cache.scale * 1.0
        let out = m.forward(x) * cache.scale + cache.last
        let loss = mean((out - x) * (out - x))

print(cache.scale)
print(cache.last.shape, cache.last.sum().item() > 0.0, m.w.sum().item() < 4.0)
"#,
        "tensor([2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0])\n\
         [2, 8] true true",
    );
}
