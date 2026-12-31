//! A list in a list is freed when the slot that holds it is written over or the
//! outer list is freed: `xs.append(v)` and `xs[i] = v` give the slot a
//! reference of its own, and `let n = xs[i]` gives `n` one. Every replaced or
//! dropped inner list used to stay allocated until the program exited.
//!
//! Freeing one too early is the worse failure, so most of this file is programs
//! that hold on to a list and then replace or drop the slot it came from. They
//! run with `MALLOC_PERTURB_`, under which freed memory is overwritten at once,
//! and also with `--linear-types` and `--source-ad`, under which no list takes
//! a reference and a store must go on keeping the name's list.

use std::path::Path;
use std::process::{Command, Output};

fn stdlib() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib")
}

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

/// `source` prints `expected`, however it is built.
#[track_caller]
fn prints(source: &str, expected: &str) {
    let dir = tempfile::tempdir().unwrap();
    for args in [&["run"][..], &["run", "--linear-types"], &["run", "--source-ad"]] {
        let out = nsl(dir.path(), source, args);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "{args:?} {:?}\n{stdout}\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(stdout.trim_end(), expected.trim_end(), "{args:?} program:\n{source}");
    }
}

/// Build `source` and run it with 150 MB of address space.
#[cfg(target_os = "linux")]
#[track_caller]
fn runs_in_150_mb(source: &str) {
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("prog");
    let out = nsl(dir.path(), source, &["build", "-o", program.to_str().unwrap()]);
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
        "{:?}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Held across a replacement, stored twice, stored over itself, copied, and
/// read by a plain assignment.
#[test]
fn a_name_read_from_a_slot_outlives_what_replaces_it() {
    prints(
        r##"fn main():
    let g = []
    let a = ["a"]
    g.append(a)
    # A name read from a slot outlives what replaces it there.
    let s = g[0]
    let o = []
    o.append("b")
    g[0] = o
    print(s)
    o.append("b2")
    print(g)
    # One list in two slots, one of them replaced.
    g.append(o)
    let c = ["c" + str(1)]
    g[0] = c
    print(g)
    # A slot stored over with what it holds.
    g[1] = g[1]
    let t = g[1]
    g[1] = t
    print(g)
    print(o)
    print(a)
    # Read, replaced and copied, again and again.
    for i in range(3):
        let u = g[0]
        let copy = u
        let v = [str(i)]
        g[0] = v
        let junk = [str(i) + "junk"]
        u.append("u")
        print(copy)
        print(v)
    print(g)
    # Assigned from a slot, not bound with `let`.
    let cur = g[0]
    for i in range(len(g)):
        cur = g[i]
        let n = ["n" + str(i)]
        g[i] = n
        print(cur)
    print(g)
    # Lists that their slots alone hold, once `made` moves on.
    for i in range(3):
        let made = ["m" + str(i)]
        g.append(made)
    let made = ["unused" + str(0)]
    for i in range(len(g)):
        let held = g[i]
        let n = ["w" + str(i)]
        g[i] = n
        let junk = [str(i) + "x"]
        print(held)
    print(g)
    # A list stored into itself.
    let cy = [["q"]]
    let cz = cy[0]
    cy[0] = cz
    print(cy)
    print(cz)
"##,
        r##"["a"]
[["b", "b2"]]
[["c1"], ["b", "b2"]]
[["c1"], ["b", "b2"]]
["b", "b2"]
["a"]
["c1", "u"]
["0"]
["0", "u"]
["1"]
["1", "u"]
["2"]
[["2"], ["b", "b2"]]
["2"]
["b", "b2"]
[["n0"], ["n1"]]
["n0"]
["n1"]
["m0"]
["m1"]
["m2"]
[["w0"], ["w1"], ["w2"], ["w3"], ["w4"]]
[["q"]]
["q"]"##,
    );
}

#[test]
fn a_walk_keeps_its_list_while_the_slot_is_written_over() {
    prints(
        r##"fn word(i: int) -> str:
    return "w" + str(i)

fn main():
    let g = []
    for i in range(3):
        let e = [word(i), word(i + 1)]
        g.append(e)
    # The loop variable is the list whose slot is replaced.
    for row in g:
        let v = [row[0] + "x"]
        g[0] = v
        g[2] = v
        print(row)
    # A walk of an element that is replaced mid-walk.
    for c in g[1]:
        let v = [c + "!"]
        g[1] = v
        print(c)
    let s = g[1]
    for c in s:
        let v = [c + "?"]
        g[1] = v
    print(s)
    print(g)
    # A read bound inside a walk of the same name.
    let t = g[0]
    for c in t:
        let t = g[1]
        let v = [c]
        g[1] = v
        print(t)
    print(t)
    print(g)
    # The same for a list that its slot alone holds.
    let h = []
    for i in range(3):
        let e = [word(i), word(i + 1)]
        h.append(e)
    let e = [word(9)]
    for i in range(len(h)):
        let s = h[i]
        for c in s:
            let v = [c + "*"]
            h[i] = v
        print(s)
    print(h)
"##,
        r##"["w0", "w1"]
["w1", "w2"]
["w1x"]
w1
w2
["w2!"]
[["w1xx"], ["w2!?"], ["w1xx"]]
["w2!?"]
["w2!?"]
[["w1xx"], ["w1xx"], ["w1xx"]]
["w0", "w1"]
["w1", "w2"]
["w2", "w3"]
[["w1*"], ["w2*"], ["w3*"]]"##,
    );
}

/// Slices, the builtins that take elements, a dict, a tuple, a struct, a
/// lambda, destructuring and a list two levels down.
#[test]
fn what_a_list_hands_on_outlives_a_replacement() {
    prints(
        r##"struct Box:
    row: list<str>

# Three rows that only their slots hold, once this returns.
fn rows() -> list<list<str>>:
    let g = []
    for i in range(3):
        let e = ["r" + str(i)]
        g.append(e)
    return g

fn replace(g: list<list<str>>):
    for i in range(len(g)):
        let n = ["n" + str(i)]
        g[i] = n
    let junk = ["junk" + str(len(g))]

fn main():
    # Each way of handing a row on gets rows of its own.
    let a = rows()
    let all = a[:]
    let tail = a[1:]
    replace(a)
    print(a)
    print(all)
    print(tail)
    let b = rows()
    let back = reversed(b)
    replace(b)
    print(back)
    let c = rows()
    let ordered = sorted(c)
    replace(c)
    print(ordered)
    let d = rows()
    let each = [x for x in d]
    replace(d)
    print(each)
    let e = rows()
    let numbered = enumerate(e)
    replace(e)
    for p in numbered:
        let (i, row) = p
        print(row)
    let f = rows()
    let paired = zip(f, f)
    replace(f)
    for p in paired:
        let (left, right) = p
        print(left)
    let g = rows()
    let dict = {}
    dict["k"] = g[0]
    let pair = (g[1], 1)
    let boxed = Box(row=g[2])
    replace(g)
    print(dict["k"])
    let (held, one) = pair
    print(held)
    print(boxed.row)
    let h = rows()
    let w = h[0]
    let first_word = || w[0]
    replace(h)
    print(first_word())
    let j = rows()
    let (x, y, z) = j
    replace(j)
    print(x)
    print(z)
    let k = rows()
    let (head, *rest) = k
    replace(k)
    print(head)
    print(rest)
    let m = rows()
    let kept = []
    let again = m[0]
    kept.append(again)
    replace(m)
    print(kept)
    # Two levels down.
    let deep = []
    let mid = []
    let leaf = ["leaf"]
    mid.append(leaf)
    deep.append(mid)
    let middle = deep[0]
    let lf = deep[0][0]
    let other = ["other"]
    deep[0][0] = other
    let empty = []
    deep[0] = empty
    print(middle)
    print(lf)
    print(deep)
"##,
        r##"[["n0"], ["n1"], ["n2"]]
[["r0"], ["r1"], ["r2"]]
[["r1"], ["r2"]]
[["r2"], ["r1"], ["r0"]]
[["r0"], ["r1"], ["r2"]]
[["r0"], ["r1"], ["r2"]]
["r0"]
["r1"]
["r2"]
["r0"]
["r1"]
["r2"]
["r0"]
["r1"]
["r2"]
r0
["r0"]
["r2"]
["r0"]
[["r1"], ["r2"]]
[["r0"]]
[["other"]]
["leaf"]
[[]]"##,
    );
}

#[test]
fn returned_lists_and_parameters_keep_their_elements() {
    prints(
        r##"fn returned(g: list<list<str>>, i: int) -> list<str>:
    let s = g[i]
    let n = ["replaced" + str(i)]
    g[i] = n
    return s

fn appended_then_returned(g: list<list<str>>) -> list<str>:
    let v = ["v" + str(1)]
    g.append(v)
    g[len(g) - 1] = ["over"]
    return v

fn replaced_by_a_callee(g: list<list<str>>):
    let n = ["by the callee"]
    g[0] = n

fn held_over_a_call(g: list<list<str>>):
    let s = g[0]
    replaced_by_a_callee(g)
    print(s)

fn lent(g: list<list<str>>, v: list<str>):
    g.append(v)
    g[len(g) - 1] = ["last"]
    print(v)

fn outer() -> list<list<str>>:
    let g = []
    for i in range(3):
        let v = ["o" + str(i)]
        g.append(v)
    let s = g[1]
    let n = ["one"]
    g[1] = n
    print(s)
    return g

fn main():
    let g = outer()
    let got = returned(g, 0)
    print(got)
    print(g)
    let v = appended_then_returned(g)
    print(v)
    held_over_a_call(g)
    print(g)
    let mine = ["mine" + str(1)]
    lent(g, mine)
    lent(g, mine)
    print(mine)
    print(g)
    let row = g[0]
    replaced_by_a_callee(g)
    print(row)
"##,
        r##"["o1"]
["o0"]
[["replaced0"], ["one"], ["o2"]]
["v1"]
["replaced0"]
[["by the callee"], ["one"], ["o2"], ["over"]]
["mine1"]
["mine1"]
["mine1"]
[["by the callee"], ["one"], ["o2"], ["over"], ["last"], ["last"]]
["by the callee"]"##,
    );
}

#[test]
fn a_model_field_keeps_its_rows() {
    prints(
        r##"model Holder():
    rows: list<list<str>> = [["m0"]]

    fn add(self, x: str):
        let v = [x]
        self.rows.append(v)

    fn swap(self, x: str):
        let s = self.rows[0]
        let n = [x]
        self.rows[0] = n
        print(s)
        print(self.rows)

fn main():
    let h = Holder()
    for i in range(3):
        h.add("a" + str(i))
        h.swap("m" + str(i + 1))
    print(h.rows)
"##,
        r##"["m0"]
[["m1"], ["a0"]]
["m1"]
[["m2"], ["a0"], ["a1"]]
["m2"]
[["m3"], ["a0"], ["a1"], ["a2"]]
[["m3"], ["a0"], ["a1"], ["a2"]]"##,
    );
}

/// `s` is bound by a comprehension and by two reads; `n` and `v` also name
/// strings.
#[test]
fn a_name_bound_in_several_ways_frees_only_its_own_references() {
    prints(
        r##"fn main():
    # `s` is bound by a comprehension and by two reads.
    let g = []
    for w in ["ab", "cd"]:
        let s = [c for c in w]
        s.append("_")
        g.append(s)
    for step in range(3):
        for i in range(len(g)):
            let s = g[i]
            let out = []
            for c in s:
                out.append(c)
            out.append(str(step))
            g[i] = out
        for i in range(len(g)):
            let s = g[i]
            print(s)
    # A name of a string that is later a read of a slot.
    let n = "x" + str(1)
    print(n)
    let n = g[0]
    print(n)
    # What a dict holds, appended under a name that is also a string.
    let d = {}
    d["k"] = ["from", "dict"]
    let kept = []
    for i in range(3):
        let v = d["k"]
        kept.append(v)
        let v = "s" + str(i)
        print(v)
    print(kept)
    print(d["k"])
"##,
        r##"["a", "b", "_", "0"]
["c", "d", "_", "0"]
["a", "b", "_", "0", "1"]
["c", "d", "_", "0", "1"]
["a", "b", "_", "0", "1", "2"]
["c", "d", "_", "0", "1", "2"]
x1
["a", "b", "_", "0", "1", "2"]
s0
s1
s2
[["from", "dict"], ["from", "dict"], ["from", "dict"]]
["from", "dict"]"##,
    );
}

#[test]
fn recursion_and_early_exits_keep_the_counts() {
    prints(
        r##"fn down(g: list<list<str>>, n: int) -> int:
    if n == 0:
        return len(g)
    let v = [str(n)]
    g.append(v)
    let s = g[0]
    g[0] = v
    let k = down(g, n - 1)
    print(s)
    print(v)
    return k

fn main():
    let h = [["h"]]
    print(down(h, 3))
    print(h)
    let both = []
    let d = {}
    for i in range(3):
        let v = [str(i) + "d"]
        both.append(v)
        d["k" + str(i)] = v
        both[0] = v
    print(both)
    print(d["k0"])
    let w = 0
    while w < 4:
        let s = both[w % 3]
        w += 1
        if w == 2:
            continue
        let n = ["w" + str(w)]
        both[(w - 1) % 3] = n
        if w == 3:
            break
        print(s)
    print(both)
    if len(both) > 2:
        let s = both[0]
        let n = ["then"]
        both[0] = n
        print(s)
    else:
        let s = both[1]
        print(s)
    print(both)
"##,
        r##"["2"]
["1"]
["3"]
["2"]
["h"]
["3"]
4
[["1"], ["3"], ["2"], ["1"]]
[["2d"], ["1d"], ["2d"]]
["0d"]
["2d"]
[["w1"], ["1d"], ["w3"]]
["w1"]
[["then"], ["1d"], ["w3"]]"##,
    );
}

/// A `grad` block turns counting off for its whole body, so the stores keep the
/// names' lists there, as they do in code after `continue` or `return`, which
/// is read by the walk over the body but never compiled.
#[test]
fn a_store_keeps_the_names_list_where_no_reference_is_counted() {
    prints(
        r##"let w = ones([3])
let keep = []
for i in range(3):
    let v = [str(i), "x"]
    keep.append(v)
    let s = keep[0]
    let n = ["g" + str(i)]
    keep[0] = n
    print(s)
let (l, g) = grad(w):
    sum(w * 2.0)
print(keep)
print(g)
"##,
        r##"["0", "x"]
["g0"]
["g1"]
[["g2"], ["1", "x"], ["2", "x"]]
tensor([2.0, 2.0, 2.0])"##,
    );
    prints(
        r##"fn main():
    let keep = []
    for i in range(3):
        let v = [str(i), "x"]
        keep.append(v)
    print(keep)
"##,
        r##"[["0", "x"], ["1", "x"], ["2", "x"]]"##,
    );
    prints(
        r##"fn main():
    let xs = []
    for i in range(3):
        let v = [str(i), "x"]
        if i < 5:
            continue
            xs.append(v)
    let w = ["k"]
    xs.append(w)
    print(xs)
    return
    xs.append(w)
"##,
        r##"[["k"]]"##,
    );
}

/// 200,000 rows of 100 are written over, about 200 MB when kept.
#[cfg(target_os = "linux")]
#[test]
fn a_replaced_row_is_freed() {
    runs_in_150_mb(
        r##"fn main():
    let rows = []
    for i in range(100):
        let row = [j for j in range(100)]
        rows.append(row)
    for step in range(2000):
        for i in range(len(rows)):
            let row = rows[i]
            let out = []
            for v in row:
                out.append(v + 1)
            rows[i] = out
    let first = rows[0]
    print(first[0])
    print("done")
"##,
    );
}

/// The same number dropped with the list that holds them.
#[cfg(target_os = "linux")]
#[test]
fn a_row_is_freed_with_the_list_that_holds_it() {
    runs_in_150_mb(
        r##"fn main():
    let total = 0
    for step in range(2000):
        let outer = []
        for i in range(100):
            let row = [j for j in range(100)]
            outer.append(row)
        total += len(outer)
    print(total)
    print("done")
"##,
    );
}
