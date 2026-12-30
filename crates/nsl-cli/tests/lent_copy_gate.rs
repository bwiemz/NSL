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
         fn back(xs: list<Tensor>) -> list<Tensor>:\n    return reversed(xs)\n\n",
        &[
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
