//! A parameter with no type is not known to be a tensor until it is stored.
//! The store takes the reference a typed parameter's would: without one the
//! caller, done with what it passed, freed the tensor under the container.

use std::path::Path;
use std::process::{Command, Output};

fn nsl(dir: &Path, files: &[(&str, &str)], args: &[&str]) -> Output {
    for (name, source) in files {
        std::fs::write(dir.join(name), source).unwrap();
    }
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .arg(dir.join(files[0].0))
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"))
        // Freed memory is overwritten, so a tensor freed too early shows.
        .env("MALLOC_PERTURB_", "165")
        .output()
        .unwrap()
}

const BOTH_AD: [&[&str]; 2] = [&[], &["--source-ad"]];

#[track_caller]
fn prints(files: &[(&str, &str)], expected: &str) {
    for flags in BOTH_AD {
        let dir = tempfile::tempdir().unwrap();
        let out = nsl(dir.path(), files, &[&["run"], flags].concat());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "{flags:?}: {:?}\n{stdout}\n{}\nprogram:\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr),
            files[0].1
        );
        let lines: Vec<&str> = stdout.split_whitespace().collect();
        let wanted: Vec<&str> = expected.split_whitespace().collect();
        assert_eq!(lines, wanted, "{flags:?} program:\n{}", files[0].1);
    }
}

const PRELUDE: &str = "struct Box:\n    t: Tensor\n\n";

/// Each case is the type of a container, how it starts, a body of
/// `put(t, out)` that stores `t` in it, and how to read it back.
#[track_caller]
fn stores_keep_their_tensor(cases: &[(&str, &str, &str, &str)]) {
    let mut source = PRELUDE.to_string();
    let mut calls = String::new();
    for (i, (ty, empty, body, read)) in cases.iter().enumerate() {
        source += &format!(
            "fn put{i}(t, out: {ty}):\n{body}\n\
             fn case{i}():\n    let out: {ty} = {empty}\n    put{i}(ones([4]) * 2.0, out)\n    \
             let junk = full([4], 99.0)\n    print({read}.sum().item())\n    \
             print(junk.sum().item())\n\n"
        );
        calls += &format!("case{i}()\n");
    }
    prints(&[("program.nsl", &(source + &calls))], &"8 396 ".repeat(cases.len()));
}

#[test]
fn a_tensor_appended_or_assigned_is_kept() {
    stores_keep_their_tensor(&[
        ("List<Tensor>", "[]", "    out.append(t)\n", "out[0]"),
        ("List<Tensor>", "[zeros([4])]", "    out[0] = t\n", "out[0]"),
        ("dict<str, Tensor>", "{}", "    out[\"k\"] = t\n", "out[\"k\"]"),
    ]);
}

#[test]
fn another_name_for_the_parameter_is_kept_too() {
    stores_keep_their_tensor(&[
        ("List<Tensor>", "[]", "    let u = t\n    let v = u\n    out.append(v)\n", "out[0]"),
        (
            "List<Tensor>",
            "[]",
            "    match t:\n        case u:\n            out.append(u)\n",
            "out[0]",
        ),
        ("List<Tensor>", "[]", "    out.append(t if 1 > 0 else t)\n", "out[0]"),
        (
            "List<Tensor>",
            "[]",
            "    let u = if 1 > 0:\n        t\n    else:\n        t\n    out.append(u)\n",
            "out[0]",
        ),
    ]);
}

#[test]
fn a_container_built_around_the_parameter_keeps_it() {
    stores_keep_their_tensor(&[
        ("List<list<Tensor>>", "[]", "    out.append([t])\n", "out[0][0]"),
        ("List<list<Tensor>>", "[]", "    let xs = [t]\n    out.append(xs)\n", "out[0][0]"),
        ("List<(Tensor, int)>", "[]", "    out.append((t, 1))\n", "out[0][0]"),
        ("List<(Tensor, int)>", "[]", "    let p = (t, 1)\n    out.append(p)\n", "out[0][0]"),
        ("List<dict<str, Tensor>>", "[]", "    out.append({\"k\": t})\n", "out[0][\"k\"]"),
        ("List<Box>", "[]", "    out.append(Box(t=t))\n", "out[0].t"),
        ("dict<str, list<Tensor>>", "{}", "    out[\"k\"] = [t]\n", "out[\"k\"][0]"),
    ]);
}

/// A training loop's history, a function value, a method, a nested function,
/// the top level and a function of another file.
#[test]
fn a_store_behind_any_call_keeps_it() {
    let helper = "fn record(loss, history: List<Tensor>):\n    history.append(loss)\n";
    let main = "from helper import record\n\n\
        fn local(t, out: List<Tensor>):\n    out.append(t)\n\n\
        fn outer(t, out: List<Tensor>):\n    local(t, out)\n\n\
        model M:\n    w: Tensor = zeros([4])\n\n    fn put(self, t, out: List<Tensor>):\n        \
        out.append(t)\n\n\
        fn run():\n    let history: List<Tensor> = []\n    let x = ones([4])\n    \
        for i in range(3):\n        let loss = x * 2.0\n        record(loss, history)\n    \
        let g = local\n    g(x * 2.0, history)\n    \
        let m = M()\n    m.put(x * 2.0, history)\n    \
        outer(x * 2.0, history)\n    \
        fn nested(t, o: List<Tensor>):\n        let u = t\n        o.append(u)\n    \
        nested(x * 2.0, history)\n    \
        let junk = full([4], 99.0)\n    for h in history:\n        print(h.sum().item())\n    \
        print(junk.sum().item())\n\n\
        run()\n\n\
        let out: List<Tensor> = []\n\
        local(ones([4]) * 2.0, out)\n\
        let more = full([4], 99.0)\n\
        print(out[0].sum().item())\n\
        print(more.sum().item())\n";
    prints(
        &[("program.nsl", main), ("helper.nsl", helper)],
        "8 8 8 8 8 8 8 396 8 396",
    );
}

/// A tuple owns what is in it wherever it goes: returned, or built inside a
/// function declared in another.
#[test]
fn a_tuple_that_leaves_the_function_keeps_it() {
    let program = "fn pair(t) -> (Tensor, int):\n    return (t, 1)\n\n\
        fn many(t) -> list<(Tensor, int)>:\n    return [(t, 2)]\n\n\
        fn save(out: List<(Tensor, int)>, p: (Tensor, int)):\n    out.append(p)\n\n\
        fn put(t, out: List<(Tensor, int)>):\n    save(out, (t, 3))\n\n\
        fn run():\n    let a = pair(ones([4]) * 2.0)\n    let b = many(ones([4]) * 2.0)\n    \
        let out: List<(Tensor, int)> = []\n    put(ones([4]) * 2.0, out)\n    \
        fn nested(t, o: List<(Tensor, int)>):\n        o.append((t, 4))\n    \
        nested(ones([4]) * 2.0, out)\n    let junk = full([4], 99.0)\n    \
        print(a[0].sum().item())\n    print(b[0][0].sum().item())\n    \
        print(out[0][0].sum().item())\n    print(out[1][0].sum().item())\n    \
        print(junk.sum().item())\n\n\
        run()\n";
    prints(&[("program.nsl", program)], "8 8 8 8 396");
}

/// A tuple with no known type is never released, so one that stays in the
/// function takes no reference: 4,000 steps of 64 KiB stay under the limit.
#[cfg(target_os = "linux")]
#[test]
fn a_tuple_that_stays_in_the_function_holds_nothing() {
    let program = "fn step(t) -> float:\n    let p = (t, 1)\n    p = (t, 2)\n    \
        let (a, b) = (t, 3)\n    let u: float = p[0].sum().item()\n    \
        let v: float = a.sum().item()\n    return u + v\n\n\
        fn run():\n    let x = ones([16384])\n    let total = 0.0\n    \
        for i in range(4000):\n        total = total + step(x * 1.0)\n    \
        print(total / 8000.0)\n\n\
        run()\n";
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), &[("program.nsl", program)], &["build", "-o", "steps"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let out = Command::new("sh")
        .args(["-c", "ulimit -v 153600; exec ./steps"])
        .current_dir(dir.path())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    assert_eq!(stdout.trim(), "16384");
}

/// A tuple that could leave but does not: the name it is bound to gives the
/// references up. 4,000 calls of 64 KiB stay under the limit.
#[cfg(target_os = "linux")]
#[test]
fn a_tuple_that_could_leave_but_stays_is_given_up() {
    let program = "fn skipped(t, out: List<(Tensor, int)>):\n    let p = (t, 1)\n    \
        if out.len() > 0:\n        out.append(p)\n\n\
        fn chosen(t, out: List<(Tensor, int)>):\n    let p = (t, 1) if 1 > 0 else (t, 2)\n    \
        if out.len() > 0:\n        out.append(p)\n\n\
        fn replaced(t, out: List<(Tensor, int)>):\n    let p = (t, 1)\n    \
        p = (zeros([4]), 2)\n    out.append(p)\n\n\
        fn run():\n    let x = ones([16384])\n    let out: List<(Tensor, int)> = []\n    \
        let others: List<(Tensor, int)> = []\n    for i in range(4000):\n        \
        skipped(x * 1.0, out)\n        chosen(x * 1.0, out)\n        \
        replaced(x * 1.0, others)\n    print(out.len() + others.len())\n\n\
        run()\n";
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), &[("program.nsl", program)], &["build", "-o", "steps"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let out = Command::new("sh")
        .args(["-c", "ulimit -v 153600; exec ./steps"])
        .current_dir(dir.path())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    assert_eq!(stdout.trim(), "4000");
}

/// Giving those references up takes nothing from what did get the tuple, or
/// from a tensor the tuple was made with.
#[test]
fn a_name_that_gives_its_tuple_up_takes_nothing_else() {
    let program = "fn total(t: Tensor) -> float:\n    return t.sum().item()\n\n\
        fn keep(t, out: List<(Tensor, int)>):\n    for i in range(3):\n        \
        let p = (t, i)\n        if i == 1:\n            out.append(p)\n\n\
        fn later(t, out: List<(int) -> float>):\n    let p = (t, 1)\n    \
        let q = (t, 2)\n    out.append(|i: int| total(p[0]) + float(i))\n    \
        if out.len() > 9:\n        out.append(|i: int| total(q[0]))\n\n\
        fn mixed(t, x: Tensor, out: List<(Tensor, Tensor)>) -> Tensor:\n    \
        let p = (t, x * 3.0)\n    if out.len() > 9:\n        out.append(p)\n    \
        let (a, b) = p\n    p = (t, x)\n    return b\n\n\
        fn run():\n    let out: List<(Tensor, int)> = []\n    keep(ones([4]) * 2.0, out)\n    \
        let fns: List<(int) -> float> = []\n    later(ones([4]) * 2.0, fns)\n    \
        let pairs: List<(Tensor, Tensor)> = []\n    \
        let b = mixed(ones([4]) * 2.0, ones([4]), pairs)\n    let junk = full([4], 99.0)\n    \
        print(out[0][0].sum().item())\n    let f = fns[0]\n    print(f(0))\n    \
        print(b.sum().item())\n    print(junk.sum().item())\n\n\
        run()\n";
    prints(&[("program.nsl", program)], "8 8 12 396");
}
