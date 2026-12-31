//! A list literal or constructor takes no reference to a named tensor unless
//! something may still read it after the name lets go. A slice, `reversed`,
//! `sorted`, `zip`, `enumerate`, `filter` or an element read hands the same
//! tensor on, so what holds the result counts too.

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

/// Each `fn` of `body` builds its holder `h` from `s = ones([4])` and returns
/// what `read` then finds there, after `s` is rebound and the memory it freed
/// is taken again.
#[track_caller]
fn holders_keep_their_tensor(prelude: &str, cases: &[(&str, &str)]) {
    let mut source = prelude.to_string();
    let mut calls = String::new();
    for (i, (build, read)) in cases.iter().enumerate() {
        source += &format!(
            "fn case{i}():\n    let s = ones([4])\n{build}    s = zeros([4])\n    \
             let junk = full([4], 99.0)\n    print({read}.sum().item())\n    \
             print(junk.sum().item())\n\n"
        );
        calls += &format!("case{i}()\n");
    }
    prints(&(source + &calls), &"4 396 ".repeat(cases.len()));
}

#[test]
fn a_copy_of_a_list_keeps_its_tensors() {
    holders_keep_their_tensor(
        "fn yes(t: Tensor) -> bool:\n    return true\n\nfn zero(t: Tensor) -> float:\n    return 0.0\n\n",
        &[
            ("    let h = reversed([s])\n", "h[0]"),
            ("    let xs = [s]\n    let h = reversed(xs)\n", "h[0]"),
            ("    let h = [s] |> reversed\n", "h[0]"),
            ("    let xs = [s]\n    let h = xs[0:1]\n", "h[0]"),
            ("    let h = sorted([s], key=zero)\n", "h[0]"),
            ("    let h = filter(yes, [s])\n", "h[0]"),
            ("    let h = zip([s], [s])\n", "h[0][0]"),
            ("    let h = enumerate([s])\n", "h[0][1]"),
            ("    let n = [[s]]\n    let h = n[0]\n", "h[0]"),
            ("    let (xs, k) = ([s], 1)\n    let h = reversed(xs)\n", "h[0]"),
            ("    let xs = [s]\n    let (ys, k) = (xs, 1)\n    let h = reversed(ys)\n", "h[0]"),
        ],
    );
}

#[test]
fn a_copy_that_is_stored_keeps_its_tensors() {
    holders_keep_their_tensor(
        "model Holder:\n    w: list<Tensor> = []\n\nfn put(m: Holder, xs: list<Tensor>):\n    \
         m.w = reversed(xs)\n\n",
        &[
            ("    let h: list<list<Tensor>> = []\n    h.append(reversed([s]))\n", "h[0][0]"),
            ("    let m = Holder()\n    put(m, [s])\n    let h = m.w\n", "h[0]"),
            ("    let h = [ones([4])]\n    for i in range(2):\n        h = reversed([s])\n", "h[0]"),
            ("    let h = [ones([4])]\n    for i in range(2):\n        h = [s][0:1]\n", "h[0]"),
        ],
    );
}

#[test]
fn an_element_read_into_a_container_keeps_its_tensor() {
    holders_keep_their_tensor(
        "struct Box:\n    t: Tensor\n\n",
        &[
            ("    let xs = [s]\n    let h = Box(t=xs[0])\n", "h.t"),
            ("    let n = [[s]]\n    let h = Box(t=n[0][0])\n", "h.t"),
            ("    let xs = [s]\n    let h = {\"k\": xs[0]}\n", "h[\"k\"]"),
        ],
    );
}

#[test]
fn a_copy_made_by_a_callee_keeps_its_tensors() {
    holders_keep_their_tensor(
        "struct Box:\n    t: Tensor\n\n\
         model Picks:\n    n: int = 0\n\n    \
         fn first(self, xs: list<Tensor>) -> list<Tensor>:\n        return xs[0:1]\n\n\
         fn back(xs: list<Tensor>) -> list<Tensor>:\n    return reversed(xs)\n\n\
         fn head(xs: list<Tensor>) -> list<Tensor>:\n    return xs[0:1]\n\n\
         fn boxed(xs: list<Tensor>) -> Box:\n    let r = reversed(xs)\n    return Box(t=r[0])\n\n\
         fn log(xs: list<Tensor>, out: list<list<Tensor>>):\n    out.append(reversed(xs))\n\n",
        &[
            ("    let h = back([s])\n", "h[0]"),
            ("    let h = head([s])\n", "h[0]"),
            ("    let m = Picks()\n    let h = m.first([s])\n", "h[0]"),
            ("    let h = boxed([s])\n", "h.t"),
            ("    let h: list<list<Tensor>> = []\n    log([s], h)\n", "h[0][0]"),
        ],
    );
}

#[test]
fn a_list_in_a_struct_or_from_a_function_value_keeps_its_tensors() {
    holders_keep_their_tensor(
        "struct Many:\n    xs: list<Tensor>\n\n\
         fn back(xs: list<Tensor>) -> list<Tensor>:\n    return reversed(xs)\n\n\
         fn same(xs: list<Tensor>) -> list<Tensor>:\n    return xs\n\n\
         model Back:\n    n: int = 0\n\n    \
         fn forward(self, xs: list<Tensor>) -> list<Tensor>:\n        return reversed(xs)\n\n\
         model Same:\n    n: int = 0\n\n    \
         fn forward(self, xs: list<Tensor>) -> list<Tensor>:\n        return xs\n\n",
        &[
            ("    let net = Back()\n    let h = net([s])\n", "h[0]"),
            ("    let net = Same()\n    let h = net([s])\n", "h[0]"),
            ("    let h = map(same, [[s]])\n", "h[0][0]"),
            ("    let g = |xs: list<Tensor>| xs\n    let h = g([s])\n", "h[0]"),
            ("    let b = Many(xs=[s])\n    let h = reversed(b.xs)\n", "h[0]"),
            ("    let b = Many(xs=[s])\n    let h = b.xs[0:1]\n", "h[0]"),
            ("    let d = {\"k\": [s]}\n    let h = reversed(d[\"k\"])\n", "h[0]"),
            ("    let t = ([s], 1)\n    let h = reversed(t[0])\n", "h[0]"),
            ("    let g = back\n    let h = g([s])\n", "h[0]"),
            ("    let g = |xs: list<Tensor>| reversed(xs)\n    let h = g([s])\n", "h[0]"),
            ("    let xs = [s]\n    let g = |i: int| reversed(xs)\n    let h = g(0)\n", "h[0]"),
            (
                "    fn g(xs: list<Tensor>) -> list<Tensor>:\n        return xs[0:1]\n    \
                 let h = g([s])\n",
                "h[0]",
            ),
        ],
    );
}

/// The references this takes are only those something can still read: loops
/// that walk copies of lists still free what each step replaces.
#[cfg(target_os = "linux")]
#[test]
fn walking_copies_of_lists_still_frees_each_step() {
    let source = r#"fn yes(t: Tensor) -> bool:
    return true

fn train(steps: int) -> float:
    let w = full([16384], 1.0)
    let b = full([16384], 1.0)
    let total = 0.0
    for i in range(steps):
        let gw = full([16384], 0.0)
        let gb = full([16384], 0.0)
        for (p, g) in zip([w, b], [gw, gb]):
            total = total + g.sum().item()
        for t in reversed([w, b]):
            total = total + t.sum().item() * 0.0
        for (k, t) in enumerate([w, b]):
            total = total + t.sum().item() * 0.0
        let order = reversed([w, b])
        for t in order:
            total = total + t.sum().item() * 0.0
        let front = [w, b][0:1]
        total = total + front[0].sum().item() * 0.0
        let kept = filter(yes, [w, b])
        total = total + kept[0].sum().item() * 0.0
        w = w - gw
        b = b - gb
    return total + w.sum().item()

print(train(4000))
"#;
    for flags in BOTH_AD {
        let dir = tempfile::tempdir().unwrap();
        let program = dir.path().join("prog");
        let args = [&["build", "-o", program.to_str().unwrap()], flags].concat();
        let built = nsl(dir.path(), source, &args);
        assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
        let run = Command::new("sh")
            .args(["-c", "ulimit -v 153600 && exec \"$0\""])
            .arg(&program)
            .env("MALLOC_ARENA_MAX", "1")
            .env("NSL_CPU_THREADS", "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&run.stdout);
        assert!(
            run.status.success(),
            "{flags:?}: {:?}\n{stdout}\n{}",
            run.status,
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(stdout.trim(), "16384", "{flags:?}");
    }
}

/// A function value may return what it is given in a container without taking
/// a reference, so a tensor taken apart and handed to one is not released when
/// its name is bound again.
#[test]
fn a_function_value_given_a_destructured_tensor_does_not_lose_it() {
    prints(
        r#"fn pair(v: float) -> (Tensor, Tensor):
    return (full([4], v), full([4], v))

fn checked(xs: list<Tensor>) -> list<Tensor>:
    print(xs.len())
    return xs

fn wrap(x: Tensor) -> list<Tensor>:
    return checked([x])

fn apply(f: (Tensor) -> list<Tensor>) -> float:
    let (a, b) = pair(1.0)
    let h = f(a)
    let (a, b) = pair(0.0)
    let junk = full([4], 99.0)
    print(junk.sum().item())
    return h[0].sum().item()

print(apply(wrap))
"#,
        "1 396 4",
    );
}

/// Only what holds the same tensor counts. A slice of a tensor, its shape or a
/// row of it is a value of its own, so the temporaries these are taken from are
/// still freed: 4,000 steps of 64 KiB stay under the limit.
#[cfg(target_os = "linux")]
#[test]
fn reading_out_of_a_tensor_does_not_keep_it() {
    let helper = "fn row(x: Tensor) -> Tensor:\n    return x[0]\n";
    let source = r#"from helper import row

struct Info:
    n: int

fn front(t: Tensor) -> Tensor:
    return t[0:8192]

fn info(t: Tensor) -> Info:
    return Info(n=t.shape[0])

fn train(steps: int) -> float:
    let w = full([16384], 1.0)
    let total = 0.0
    for i in range(steps):
        let y = front(w * 1.0)
        let seen = info(w * 1.0)
        let z = row(w * 1.0)
        total = total + y.sum().item() * 0.0 + z.sum().item() * 0.0
    return total + w.sum().item()

print(train(4000))
"#;
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("helper.nsl"), helper).unwrap();
    let program = dir.path().join("prog");
    let built = nsl(dir.path(), source, &["build", "-o", program.to_str().unwrap()]);
    assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
    let run = Command::new("sh")
        .args(["-c", "ulimit -v 153600 && exec \"$0\""])
        .arg(&program)
        .env("MALLOC_ARENA_MAX", "1")
        .env("NSL_CPU_THREADS", "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success(), "{:?}\n{stdout}\n{}", run.status, String::from_utf8_lossy(&run.stderr));
    assert_eq!(stdout.trim(), "16384");
}

/// A field the program assigns somewhere is still followed to what a function
/// value put there.
#[test]
fn a_slice_of_an_assigned_field_keeps_what_a_function_value_put_there() {
    prints(
        r#"struct KV:
    ks: list<Tensor>

fn reset(c: KV):
    c.ks = []

fn run():
    let make = |a: Tensor| KV(ks=[a])
    let out: list<list<Tensor>> = []
    for i in range(3):
        let w = full([4], 1.0)
        let cache = make(w)
        out.append(cache.ks[0:1])
        let next = make(w * 1.0)
        let ks = next.ks
        out.append(ks[0:1])
    let junk = full([4], 99.0)
    for h in out:
        print(h[0].sum().item())
    print(junk.sum().item())

run()
"#,
        "4 4 4 4 4 4 396",
    );
}

/// Each call is walked once however deep it nests, and each lambda once a
/// round. Walking them once for each path that reaches them takes time
/// exponential in the depth: these would not finish building.
#[test]
fn deeply_nested_calls_build() {
    let nest = |open: &str, close: &str| format!("{}s{}", open.repeat(40), close.repeat(40));
    // A function value wrapped in itself over and over.
    let rebinds = "    step = |xs: list<Tensor>| step(xs)\n".repeat(16);
    // Each lambda reads two elements of what the one before made.
    let mut chain = String::from("    let k0 = f(s)\n");
    for i in 1..24 {
        let last = i - 1;
        chain += &format!(
            "    let w{i} = |xs: list<Tensor>| two(k{last}[0][0], k{last}[0][0])\n    \
             let k{i} = [w{i}(s)]\n"
        );
    }
    let source = format!(
        r#"fn f(x: list<Tensor>) -> list<list<Tensor>>:
    return [x]

fn run():
    let g = f
    let two = |a: Tensor, b: Tensor| [a, b]
    let s = [ones([4])]
    let y = {}
    let z = {}
    let step = |xs: list<Tensor>| reversed(xs)
{rebinds}    let t = step(s)
{chain}    s = [zeros([4])]
    let junk = full([4], 99.0)
    print(y[0].sum().item())
    print(z[0].sum().item())
    print(t[0].sum().item())
    print(k23[0][0].sum().item())
    print(junk.sum().item())

run()
"#,
        nest("g(", ")[0]"),
        nest("reversed(", ")"),
    );
    prints(&source, "4 4 4 4 396");
}

/// `x |> f` is `f(x)`, for a function value too.
#[test]
fn a_pipe_into_a_function_value_keeps_its_tensors() {
    holders_keep_their_tensor(
        "",
        &[
            ("    let f = |xs: list<Tensor>| reversed(xs)\n    let h = [s] |> f\n", "h[0]"),
            ("    let f = |xs: list<Tensor>| xs\n    let h = [s] |> f\n", "h[0]"),
        ],
    );
}

/// Lambdas that call each other are analysed until nothing more is found, not
/// once each with whatever was known at the time.
#[test]
fn lambdas_that_call_each_other_keep_their_tensors() {
    prints(
        r#"fn run():
    let s1 = ones([4])
    let s2 = ones([4])
    let a = |xs: list<Tensor>| [ones([4])]
    let b = |xs: list<Tensor>| [ones([4])]
    for i in range(2):
        b = |xs: list<Tensor>| a(xs)
        a = |xs: list<Tensor>| reversed(xs) if len(xs) > 0 else b(xs)
    let h = [a([s1]), b([s2])]
    s1 = zeros([4])
    s2 = zeros([4])
    let junk = full([4], 99.0)
    print(h[0][0].sum().item())
    print(h[1][0].sum().item())
    print(junk.sum().item())

run()
"#,
        "4 4 396",
    );
}

/// A call takes a reference to an argument only if what it returns can hold
/// it: 4,000 steps of 64 KiB tensors, each replaced before its result is read,
/// stay under the limit.
#[cfg(target_os = "linux")]
#[test]
fn a_result_that_cannot_hold_an_argument_does_not_keep_it() {
    let source = r#"struct Batch:
    x: Tensor
    y: Tensor

struct Entry:
    loss: Tensor

model Loss:
    n: int = 0

    fn forward(self, b: Batch) -> (Tensor, Tensor):
        return (b.x.sum(), b.y.sum())

fn sqnorm(t: Tensor) -> Tensor:
    return (t * t).sum()

fn record(metrics: list<Tensor>, log: list<Entry>):
    log.append(Entry(loss=metrics[0]))

fn train(steps: int) -> float:
    let net = Loss()
    let norms = |ps: list<Tensor>| [ps[0].sum(), ps[1].sum()]
    let log: list<Entry> = []
    let x = full([16384], 1.0)
    let y = full([16384], 1.0)
    let total = 0.0
    for step in range(steps):
        let out = net(Batch(x=x, y=y))
        let n = norms([x, y])
        let m = map(sqnorm, [x, y])
        let g = full([16384], 0.0)
        let get = |k: int| [g, x]
        let h = get(0)
        x = x * 1.0
        y = y * 1.0
        let loss = x.sum()
        let pred = full([16384], 1.0)
        record([loss, pred], log)
        total = total + out[1].item() + n[0].item() + m[0].item() + h[0].sum().item()
    return total / log[0].loss.item()

print(train(4000))
"#;
    for flags in BOTH_AD {
        let dir = tempfile::tempdir().unwrap();
        let program = dir.path().join("prog");
        let args = [&["build", "-o", program.to_str().unwrap()], flags].concat();
        let built = nsl(dir.path(), source, &args);
        assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
        let run = Command::new("sh")
            .args(["-c", "ulimit -v 153600 && exec \"$0\""])
            .arg(&program)
            .env("MALLOC_ARENA_MAX", "1")
            .env("NSL_CPU_THREADS", "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&run.stdout);
        assert!(
            run.status.success(),
            "{flags:?}: {:?}\n{stdout}\n{}",
            run.status,
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(stdout.trim(), "12000", "{flags:?}");
    }
}
