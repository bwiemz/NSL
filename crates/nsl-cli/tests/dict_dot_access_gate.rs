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
