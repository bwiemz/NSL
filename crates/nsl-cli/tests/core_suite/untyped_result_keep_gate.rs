//! An operator's result has no type where an operand has none: what an
//! unannotated lambda returns, or an untyped parameter. It is a tensor all the
//! same, released by the statement that made it or by the name that holds it.
//! Whatever keeps it past that takes a reference: without one a container,
//! another name or a closure was left with a freed tensor.

use std::path::Path;
use std::process::{Command, Output};

fn nsl(dir: &Path, source: &str, args: &[&str]) -> Output {
    std::fs::write(dir.join("program.nsl"), source).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .arg(dir.join("program.nsl"))
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"))
        // Freed memory is overwritten, so a tensor freed too early shows.
        .env("MALLOC_PERTURB_", "165")
        .output()
        .unwrap()
}

const BOTH_AD: [&[&str]; 2] = [&[], &["--source-ad"]];

/// `y` is four ones, and `f(y) + y` a tensor of no known type that sums to 12.
const PRELUDE: &str = "struct Box:\n    t: Tensor\n\n";
const START: &str = "    let y = ones([4])\n    let f = |z| z + y\n";

/// Each case is the body of a function that prints sums of what it kept.
#[track_caller]
fn prints(items: &str, cases: &[(&str, &str)]) {
    let mut source = format!("{PRELUDE}{items}");
    let mut calls = String::new();
    let mut wanted = Vec::new();
    for (i, (body, expected)) in cases.iter().enumerate() {
        source += &format!("fn case{i}():\n{START}{body}\n");
        calls += &format!("case{i}()\n");
        wanted.extend(expected.split_whitespace());
    }
    source += &calls;
    for flags in BOTH_AD {
        let dir = tempfile::tempdir().unwrap();
        let out = nsl(dir.path(), &source, &[&["run"], flags].concat());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "{flags:?}: {:?}\n{stdout}\n{}\nprogram:\n{source}",
            out.status,
            String::from_utf8_lossy(&out.stderr),
        );
        let lines: Vec<&str> = stdout.split_whitespace().collect();
        assert_eq!(lines, wanted, "{flags:?} program:\n{source}");
    }
}

#[test]
fn a_container_keeps_an_operator_result_of_no_known_type() {
    prints(
        "",
        &[
            (
                "    let t = (y, f(y) + y)\n    let (a, b) = t\n    print(sum(b).item())\n",
                "12",
            ),
            ("    let t = (f(y) + y, 1)\n    print(sum(t[0]).item())\n", "12"),
            ("    let xs = [f(y) + y]\n    print(sum(xs[0]).item())\n", "12"),
            ("    let xs = []\n    xs.append(f(y) + y)\n    print(sum(xs[0]).item())\n", "12"),
            ("    let d = {\"k\": f(y) + y}\n    print(sum(d[\"k\"]).item())\n", "12"),
            ("    let b = Box(f(y) + y)\n    print(sum(b.t).item())\n", "12"),
            (
                "    let xs = [f(y) + y for i in range(2)]\n    print(sum(xs[1]).item())\n",
                "12",
            ),
            ("    let xs = [(f(y) + y).to(f32)]\n    print(sum(xs[0]).item())\n", "12"),
            (
                "    let xs = [f(y) + y if 1 > 0 else f(y) * y]\n    print(sum(xs[0]).item())\n",
                "12",
            ),
        ],
    );
}

#[test]
fn a_container_keeps_it_after_the_name_is_bound_again() {
    let stores = [
        "    let xs = [z]\n",
        "    let xs = []\n    xs.append(z)\n",
        "    let xs = [y]\n    xs[0] = z\n",
        "    let t = (z, 1)\n    let xs = [t[0]]\n",
    ];
    let mut cases: Vec<(String, &str)> = stores
        .iter()
        .map(|store| {
            let body = format!(
                "    let z = f(y) + y\n{store}    z = y\n    print(sum(xs[0]).item())\n"
            );
            (body, "12")
        })
        .collect();
    cases.push((
        "    let d = {\"k\": y}\n    let z = f(y) + y\n    d[\"k\"] = z\n    z = y\n    \
         print(sum(d[\"k\"]).item())\n"
            .to_string(),
        "12",
    ));
    cases.push((
        "    let z = f(y) + y\n    let b = Box(z)\n    z = y\n    print(sum(b.t).item())\n"
            .to_string(),
        "12",
    ));
    // A function value's result, held by a name.
    cases.push((
        "    let z = f(y)\n    let xs = [z]\n    z = y\n    print(sum(xs[0]).item())\n".to_string(),
        "8",
    ));
    let cases: Vec<(&str, &str)> = cases.iter().map(|(body, out)| (body.as_str(), *out)).collect();
    prints("", &cases);
}

#[test]
fn another_name_or_a_closure_keeps_it() {
    prints(
        "",
        &[
            ("    let z = f(y) + y\n    let q = z\n    z = y\n    print(sum(q).item())\n", "12"),
            (
                "    let z = f(y) + y\n    let q = y\n    q = z\n    z = y\n    \
                 print(sum(q).item())\n",
                "12",
            ),
            (
                "    let z = f(y) + y\n    let q = z\n    z += y\n    print(sum(q).item())\n    \
                 print(sum(z).item())\n",
                "12 16",
            ),
            (
                "    let z = f(y) + y\n    z = z\n    let q = z\n    q = q\n    \
                 print(sum(q).item())\n    print(sum(z).item())\n",
                "12 12",
            ),
            (
                "    let z = f(y) + y\n    let g = |k| k + z\n    z = y\n    \
                 print(sum(g(y)).item())\n",
                "16",
            ),
            (
                "    let fs = []\n    for i in range(2):\n        let z = f(y) + y\n        \
                 fs.append(|k| k + z)\n    print(sum(fs[0](y)).item())\n",
                "16",
            ),
            // What a closure hands back of what it captured outlives it. This
            // printed the junk's sum.
            (
                "    let z = f(y) + y\n    let g = |k| z\n    let r = g(y)\n    z = y\n    \
                 g = |k| k\n    let junk = full([4], 99.0)\n    print(sum(r).item())\n    \
                 print(sum(junk).item())\n",
                "12 396",
            ),
            (
                "    let z = f(y) + y\n    let g = |k| [z]\n    let r = g(y)\n    z = y\n    \
                 g = |k| [k]\n    let junk = full([4], 99.0)\n    print(sum(r[0]).item())\n    \
                 print(sum(junk).item())\n",
                "12 396",
            ),
            // The same through a tuple, and through a function that returns
            // what it is given.
            (
                "    let z = f(y) + y\n    let g = |k| (z, 1)\n    let r = g(y)\n    z = y\n    \
                 g = |k| (k, 1)\n    let junk = full([4], 99.0)\n    print(sum(r[0]).item())\n    \
                 print(sum(junk).item())\n",
                "12 396",
            ),
            (
                "    let same = |t| t\n    let z = f(y) + y\n    let g = |k| same(z)\n    \
                 let r = g(y)\n    z = y\n    g = |k| k\n    let junk = full([4], 99.0)\n    \
                 print(sum(r).item())\n    print(sum(junk).item())\n",
                "12 396",
            ),
            // Several captures of both kinds, in the order the closure frees
            // them.
            (
                "    let a = f(y) + y\n    let b = f(y) * y\n    let t = (y * 2.0, y)\n    \
                 let h = |p| p * 2.0\n    let g = |k| sum(a + b + t[0] + t[1] + k + h(a))\n    \
                 a = y\n    b = y\n    t = (y, y)\n    h = |p| p\n    \
                 let junk = full([4], 99.0)\n    print(g(y).item())\n    \
                 print(sum(junk).item())\n",
                "60 396",
            ),
        ],
    );
}

#[test]
fn an_untyped_parameter_gives_results_that_are_kept_too() {
    let items = "\
fn ten(x: Tensor) -> Tensor:
    return x

fn pack(t) -> List<Tensor>:
    return [t]

fn relay(t) -> List<Tensor>:
    return pack(t)

fn grow(x, out: List<Tensor>):
    out.append(x * 3.0)
    let z = x * 3.0
    out.append(z)

fn adder(t) -> (Tensor) -> Tensor:
    return |k: Tensor| ten(k + t)

";
    prints(
        items,
        &[
            (
                "    let out: List<Tensor> = []\n    grow(y, out)\n    \
                 print(sum(out[0]).item())\n    print(sum(out[1]).item())\n",
                "12 12",
            ),
            (
                "    let z = f(y) + y\n    let xs = relay(z)\n    z = y\n    \
                 let ws = relay(f(y) + y)\n    print(sum(xs[0]).item())\n    \
                 print(sum(ws[0]).item())\n",
                "12 12",
            ),
            (
                "    let z = f(y) + y\n    let g = adder(z)\n    z = y\n    \
                 let h = adder(f(y) + y)\n    print(sum(g(y)).item())\n    \
                 print(sum(h(y)).item())\n",
                "16 16",
            ),
        ],
    );
}
