//! A function that returns a string, a list of numbers or the like frees its
//! tensor locals, and whatever else holds one of them can still read it.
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

/// 4 MB tensors, 60 times over in each part: 240 MB for any that frees nothing.
#[test]
#[cfg(target_os = "linux")]
fn functions_returning_no_tensor_free_their_tensors() {
    runs_in_150_mb(
        r#"let x = ones([1000, 1000])

fn m0(x: Tensor) -> str:
    let y = x * 2.0
    return "ok"

let last0 = ""
for i in range(60):
    last0 = m0(x)
print(last0)

fn m1(x: Tensor) -> str:
    let y = x * 2.0
    let z = y + 1.0
    let m = sum(z).item()
    return f"m={m}"

let last1 = ""
for i in range(60):
    last1 = m1(x)
print(last1)

fn m2(x: Tensor) -> List<float>:
    let y = x * 2.0
    let z = y + 1.0
    return [sum(y).item(), sum(z).item()]

let last2: List<float> = []
for i in range(60):
    last2 = m2(x)
print(last2[0])
print(last2[1])

fn m3(x: Tensor) -> List<float>:
    let y = x * 2.0
    return []

let last3: List<float> = []
for i in range(60):
    last3 = m3(x)
print(len(last3))

fn m4(x: Tensor) -> Dict<str, float>:
    let y = x * 2.0
    return {"a": sum(y).item()}

let last4 = {"a": 0.0}
for i in range(60):
    last4 = m4(x)
print(last4["a"])

struct M:
    a: float
    name: str

fn m5(x: Tensor) -> M:
    let y = x * 2.0
    return M(a=sum(y).item(), name="y")

let last5 = M(a=0.0, name="")
for i in range(60):
    last5 = m5(x)
print(last5.a)
print(last5.name)

fn m6(x: Tensor) -> (float, str):
    let y = x * 2.0
    let out = (sum(y).item(), "y")
    return out

let last6 = (0.0, "")
for i in range(60):
    last6 = m6(x)
let (a6, b6) = last6
print(a6)
print(b6)

fn m7(x: Tensor) -> str:
    let y = x * 2.0
    for j in range(3):
        let z = y + 1.0
        if j == 1:
            return "early"
    return "late"

let last7 = ""
for i in range(60):
    last7 = m7(x)
print(last7)

fn m8(x: Tensor) -> List<int>:
    let y = x * 2.0
    if sum(y).item() > 0.0:
        let z = y * 2.0
        return [1, 2]
    return [3]

let last8: List<int> = []
for i in range(60):
    last8 = m8(x)
print(last8[1])

fn m9(x: Tensor) -> str:
    let y = x * 2.0
    let empty = []
    let k = |v| v
    let parts = ["a", "b"]
    return parts[0]

let last9 = ""
for i in range(60):
    last9 = m9(x)
print(last9)

model Meter:
    n: int = 1

    fn report(self, x: Tensor) -> str:
        let y = x * 2.0
        let v = sum(y).item()
        return f"v={v}"

let meter = Meter()
let last10 = ""
for i in range(60):
    last10 = meter.report(x)
print(last10)

fn m11(x: Tensor) -> str:
    x = x * 2.0
    return "ok"

let last11 = ""
for i in range(60):
    last11 = m11(x)
print(last11)
print("done")
"#,
    );
}

/// A callee whose parameter has no type stores it without a reference.
#[test]
fn a_tensor_an_untyped_parameter_stored_is_kept() {
    prints(
        r#"fn push(store: List<Tensor>, v):
    store.append(v)

fn f(x: Tensor, store: List<Tensor>) -> str:
    let y = x * 2.0
    push(store, y)
    return "ok"

let x = ones([4, 4])
let store: List<Tensor> = []
print(f(x, store))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(store[0]).item())
"#,
        "ok 32",
    );
    prints(
        r#"fn push(d: Dict<str, Tensor>, v):
    d["a"] = v

fn f(x: Tensor, d: Dict<str, Tensor>) -> str:
    let y = x * 2.0
    push(d, y)
    return "ok"

let x = ones([4, 4])
let d: Dict<str, Tensor> = {}
print(f(x, d))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(d["a"]).item())
"#,
        "ok 32",
    );
    prints(
        r#"fn keep(store: List<(Tensor, int)>, v):
    store.append((v, 1))

fn f(x: Tensor, store: List<(Tensor, int)>) -> str:
    let y = x * 2.0
    keep(store, y)
    return "ok"

let x = ones([4, 4])
let store: List<(Tensor, int)> = []
print(f(x, store))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
let (t, n) = store[0]
print(sum(t).item())
"#,
        "ok 32",
    );
    prints(
        r#"model Sink:
    w: Tensor = ones([4, 4])

    fn push(self, store: List<Tensor>, v):
        store.append(v)

fn f(x: Tensor, store: List<Tensor>, s: Sink) -> str:
    let y = x * 2.0
    s.push(store, y)
    return "ok"

let x = ones([4, 4])
let store: List<Tensor> = []
let s = Sink()
print(f(x, store, s))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(store[0]).item())
"#,
        "ok 32",
    );
}

/// A name some pattern binds may hold what it was lent on one path and its own
/// tensor on another.
#[test]
fn a_name_a_pattern_also_binds_is_kept() {
    prints(
        r#"fn f(x: Tensor, store: List<Tensor>, k: int) -> str:
    if k == 1:
        for h in store:
            print(sum(h).item())
    elif k == 2:
        let h = x * 2.0
        print(sum(h).item())
    return "ok"

let x = ones([4, 4])
let store: List<Tensor> = [ones([4, 4]) * 2.0]
print(f(x, store, 1))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(store[0]).item())
"#,
        "32 ok 32",
    );
    prints(
        r#"fn f(x: Tensor, p: Tensor, k: int) -> str:
    if k > 0:
        let i = 0
        for t in [p]:
            print(1)
    else:
        let t = x * 2.0
    return "ok"

let x = ones([4, 4])
let p = ones([4, 4]) * 2.0
print(f(x, p, 1))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(p).item())
"#,
        "1 ok 32",
    );
    prints(
        r#"fn f(x: Tensor, p: Tensor, k: int) -> str:
    if k > 0:
        match p:
            case t:
                print(1)
    else:
        let t = x * 2.0
    return "ok"

let x = ones([4, 4])
let p = ones([4, 4]) * 2.0
print(f(x, p, 1))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(p).item())
"#,
        "1 ok 32",
    );
    prints(
        r#"fn f(x: Tensor, p: Tensor, k: int) -> str:
    if k > 0:
        let t = p
    else:
        let t = x * 2.0
    let z = [t for t in range(2)]
    return "ok"

let x = ones([4, 4])
let p = ones([4, 4]) * 2.0
print(f(x, p, 1))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(p).item())
"#,
        "ok 32",
    );
    prints(
        r#"fn f(x: Tensor, p: Tensor, k: int) -> str:
    match k:
        case 1:
            let t = p
        case _:
            let t = x * 2.0
    let z = [t for t in range(2)]
    return "ok"

let x = ones([4, 4])
let p = ones([4, 4]) * 2.0
print(f(x, p, 1))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(p).item())
"#,
        "ok 32",
    );
    prints(
        r#"fn f(x: Tensor, p: Tensor, store: List<Tensor>) -> str:
    let t = x * 2.0
    for i in range(3):
        if i == 1:
            return "ok"
        let t = p
    for t in store:
        print(1)
    return "no"

let x = ones([4, 4])
let p = ones([4, 4]) * 2.0
let store: List<Tensor> = []
print(f(x, p, store))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(p).item())
"#,
        "ok 32",
    );
    prints(
        r#"fn f(x: Tensor, p: Tensor) -> str:
    let t = x * 2.0
    let i = 0
    while i < 3:
        if i == 1:
            return "ok"
        let t = p
        i = i + 1
    for t in [1]:
        print(t)
    return "no"

let x = ones([4, 4])
let p = ones([4, 4]) * 2.0
print(f(x, p))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(p).item())
"#,
        "ok 32",
    );
}

#[test]
fn what_else_holds_a_local_can_still_read_it() {
    prints(
        r#"struct Box:
    t: Tensor

fn stats(xs: List<Tensor>, b: Box, p: (Tensor, int), d: Dict<str, Tensor>) -> List<float>:
    let a = xs[0]
    let last = xs[-1]
    let f = b.t
    let (t, n) = p
    let r = d["k"]
    let acc: List<float> = []
    for e in xs:
        let again = e
        acc.append(sum(again).item())
    let [m, o] = [a, last]
    for (i, v) in enumerate(reversed(xs)):
        acc.append(sum(v).item())
    match b.t:
        case g:
            acc.append(sum(g).item())
    acc.append(sum(a).item() + sum(f).item() + sum(t).item() + sum(r).item() + sum(m).item() + sum(o).item())
    return acc

let x = ones([4, 4])
let xs: List<Tensor> = [x * 1.0, x * 2.0]
let b = Box(t=x * 3.0)
let p: (Tensor, int) = (x * 4.0, 1)
let d: Dict<str, Tensor> = {"k": x * 5.0}
for i in range(3):
    let acc = stats(xs, b, p, d)
    for v in acc:
        print(v)
let j = x * 7.0
let k = ones([4, 4]) * 9.0
print(sum(xs[0]).item() + sum(xs[1]).item())
print(sum(b.t).item())
let (pt, pn) = p
print(sum(pt).item())
print(sum(d["k"]).item())
"#,
        "16 32 32 16 48 256 16 32 32 16 48 256 16 32 32 16 48 256 48 48 64 80",
    );
    prints(
        r#"model Tracker:
    n: int = 1
    last: Tensor = zeros([4, 4])
    hist: List<Tensor> = []

    fn update(self, x: Tensor) -> str:
        let y = x * 2.0
        self.last = y
        let z = y + 1.0
        self.hist.append(z)
        let again = self.last
        return "ok"

    fn peek(self, x: Tensor) -> List<float>:
        let cur = self.last
        let h = self.hist[0]
        let tmp = cur + h
        return [sum(cur).item(), sum(h).item(), sum(tmp).item()]

let t = Tracker()
let x = ones([4, 4])
for i in range(5):
    print(t.update(x))
    for v in t.peek(x):
        print(v)
let j = x * 7.0
print(sum(t.last).item())
print(sum(t.hist[0]).item())
print(sum(t.hist[4]).item())
"#,
        "ok 32 48 80 ok 32 48 80 ok 32 48 80 ok 32 48 80 ok 32 48 80 32 48 48",
    );
    prints(
        r#"struct Box:
    t: Tensor

fn step(x: Tensor, store: List<Tensor>, boxes: List<Box>) -> str:
    x = x * 2.0
    store.append(x)
    let a = x
    store.append(a)
    x = x + 1.0
    boxes.append(Box(t=x))
    let row = x[0]
    store.append(row)
    for i in range(2):
        x = x + 1.0
        store.append(x)
    return "ok"

let base = ones([4, 4])
let store: List<Tensor> = []
let boxes: List<Box> = []
let r = step(base, store, boxes)
let r2 = step(base, store, boxes)
let j = base * 7.0
let k = ones([4, 4]) * 9.0
print(r)
for t in store:
    print(sum(t).item())
print(sum(boxes[0].t).item())
print(sum(boxes[1].t).item())
print(sum(base).item())
"#,
        "ok 32 32 12 64 80 32 32 12 64 80 48 48 16",
    );
    prints(
        r#"struct Box:
    t: Tensor

fn keep_it(store: List<Tensor>, v: Tensor):
    store.append(v)

fn fill(x: Tensor, store: List<Tensor>, boxes: List<Box>, pairs: List<(Tensor, int)>, d: Dict<str, Tensor>, nest: List<List<Tensor>>, fns: List<(int) -> Tensor>) -> str:
    let y = x * 2.0
    store.append(y)
    let alias = y
    store.append(alias)
    let row = y[0]
    store.append(row)
    let sl = y[0:2]
    store.append(sl)
    let tr = y.transpose(0, 1)
    store.append(tr)
    let c = y.contiguous()
    store.append(c)
    let z = y + 1.0
    keep_it(store, z)
    let b = y + 2.0
    boxes.append(Box(t=b))
    let p = y + 3.0
    pairs.append((p, 1))
    let q = y + 4.0
    d["q"] = q
    let n = y + 5.0
    nest.append([n])
    let cap = y + 6.0
    fns.append(|i: int| cap)
    for e in [y + 7.0]:
        store.append(e)
    let piped = y if sum(x).item() > 0.0 else x
    store.append(piped)
    return "ok"

let x = ones([4, 4])
let store: List<Tensor> = []
let boxes: List<Box> = []
let pairs: List<(Tensor, int)> = []
let d: Dict<str, Tensor> = {}
let nest: List<List<Tensor>> = []
let fns: List<(int) -> Tensor> = []
let r = fill(x, store, boxes, pairs, d, nest, fns)
for i in range(20):
    let j = x * 7.0
    let k = ones([4, 4]) * 9.0
print(r)
for t in store:
    print(sum(t).item())
print(sum(boxes[0].t).item())
let (pt, pn) = pairs[0]
print(sum(pt).item())
print(sum(d["q"]).item())
print(sum(nest[0][0]).item())
let f0 = fns[0]
print(sum(f0(0)).item())
"#,
        "ok 32 32 8 16 32 32 48 144 32 64 80 96 112 128",
    );
    prints(
        r#"struct Out:
    t: Tensor
    name: str

fn as_list(x: Tensor) -> List<Tensor>:
    let y = x * 2.0
    let l = [y, y[0]]
    return l

fn as_dict(x: Tensor) -> Dict<str, Tensor>:
    let y = x * 3.0
    let d = {"y": y}
    return d

fn as_struct(x: Tensor) -> Out:
    let y = x * 4.0
    let o = Out(t=y, name="y")
    return o

fn as_tuple(x: Tensor) -> (Tensor, str):
    let y = x * 5.0
    let p = (y, "y")
    return p

fn as_nested(x: Tensor) -> List<Out>:
    let y = x * 6.0
    let all = [Out(t=y, name="a")]
    return all

fn as_fn(x: Tensor) -> (int) -> Tensor:
    let y = x * 7.0
    let f = |i: int| y
    return f

let x = ones([4, 4])
let l = as_list(x)
let d = as_dict(x)
let o = as_struct(x)
let p = as_tuple(x)
let n = as_nested(x)
let f = as_fn(x)
let j1 = x * 70.0
let j2 = x * 90.0
let j3 = x * 110.0
print(sum(l[0]).item())
print(sum(l[1]).item())
print(sum(d["y"]).item())
print(sum(o.t).item())
let (pt, pn) = p
print(sum(pt).item())
print(sum(n[0].t).item())
print(sum(f(0)).item())
"#,
        "32 8 48 64 80 96 112",
    );
    prints(
        r#"fn f(x: Tensor, store: List<Tensor>) -> str:
    let y = x * 2.0
    store.append(y)
    let k = |v| v
    let z = k(y)
    let w = z
    return "ok"

fn g(x: Tensor, store: List<Tensor>) -> str:
    let y = x * 3.0
    store.append(y)
    let k = |v| v
    let z = k(y)
    let w: Tensor = z
    let q: Tensor = z
    return "ok"

fn h(x: Tensor, store: List<Tensor>) -> str:
    let y = x * 4.0
    store.append(y)
    let k = |v| v
    let w = x * 1.0
    let q = x * 1.0
    if sum(x).item() > 0.0:
        let z = k(y)
        w = z
        q = z
    return "ok"

let x = ones([4, 4])
let store: List<Tensor> = []
print(f(x, store))
print(g(x, store))
print(h(x, store))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
for t in store:
    print(sum(t).item())
"#,
        "ok ok ok 32 48 64",
    );
}
