//! A `for` or a comprehension that takes apart what `zip` or `enumerate` make
//! builds no list of pairs: it counts, and reads element i of each list. The
//! pairs, a list each, were never freed.
//!
//! The pairs held what the lists held before the first pass, and the loop still
//! reads that: a list that the body could write is copied first.
//!
//! The copies hold no reference to anything, so this is only sound where
//! nothing releases an element they or the loop's names hold. Much of this file
//! is programs that replace or keep what a loop walks. They allocate other
//! values before reading it back and run with `MALLOC_PERTURB_`, under which
//! freed memory is overwritten at once.
//!
//! The memory test runs a built program under an address-space limit that it
//! can only meet when no pairs are made and every copy is freed.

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

/// Run `source` and compare what it prints.
#[track_caller]
fn prints(source: &str, expected: &str) {
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), source, &["run"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{:?}\n{stdout}\n{}\nprogram:\n{source}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(stdout.trim_end(), expected.trim_end(), "program:\n{source}");
}

#[test]
fn a_pair_loop_prints_what_the_pairs_did() {
    // Unequal and empty lists, a list with itself, lists made for the loop,
    // break, continue and return, every kind of element, nested patterns,
    // `_`, comprehensions, and names that live on after their loop. The
    // output is what building the pairs printed.
    prints(
        r##"struct Box:
    items: list<int>

fn two_fresh(a: list<int>, lim: int) -> int:
    for (x, y) in zip([v * 2 for v in a], a[1:]):
        for (i, z) in enumerate(sorted(a)):
            if z + x + y > lim:
                return z * 1000 + i + x * 100 + y * 10
    return -1

fn pairs(a: list<int>, b: list<int>) -> int:
    let t = 0
    for (x, y) in zip(a, b):
        if x == 2:
            continue
        if x == 5:
            break
        t += x * y
    return t

fn kept_after(a: list<str>) -> str:
    let last = "none"
    let n = -1
    for (i, s) in enumerate(a):
        last = s
        n = i
    return last + str(n)

fn main():
    let a = [1, 2, 3, 4, 5, 6]
    let b = [10, 20, 30, 40]
    let e: list<int> = []
    for (x, y) in zip(a, b):
        print(x, y)
    for (x, y) in zip(b, a):
        print(x, y)
    for (x, y) in zip(a, e):
        print("never", x, y)
    for (x, y) in zip(e, a):
        print("never", x, y)
    for (i, x) in enumerate(e):
        print("never", i, x)
    for (x, y) in zip(a, a):
        print(x + y)
    for (x, y) in zip(a[1:], a):
        print(x - y, x, y)
    for (x, y) in zip([7, 8, 9], sorted([3, 1, 2])):
        print(x, y)
    for (x, y) in (zip(reversed(a), "p q r".split(" "))):
        print(x, y)
    for (i, x) in enumerate([v + 100 for v in a]):
        print(i, x)
    print(pairs(a, a))
    print(two_fresh(a, 9), two_fresh(a, 100))
    print(kept_after(["u", "v", "w"]), kept_after([]))
    let f = [0.5, 1.5, 2.5]
    let flags = [true, false, true]
    for (x, y) in zip(f, flags):
        print(x * 2.0, y)
    for (i, y) in enumerate(flags):
        if y:
            print("yes", i)
    let words = ["alpha" + str(1), "beta" + str(2)]
    for (i, w) in enumerate(words):
        print(i, w, len(w))
    for (w, x) in zip(words, f):
        print(w + "!", x)
    let rows = [[1, 2], [3, 4], [5]]
    for (r, s) in zip(rows, rows[1:]):
        print(r, s)
    for (i, r) in enumerate(rows):
        print(i, r, len(r))
    for (_, y) in zip(a, b):
        print(y)
    for (x, _) in zip(a, b):
        print(x)
    for (_, _) in zip(a, b):
        print(".")
    for (i, _) in enumerate(b):
        print(i)
    for (_, v) in enumerate(b):
        print(v)
    let nested = [(1, (2, 3)), (4, (5, 6))]
    for (p, (q, r)) in zip([p for (p, _) in nested], [s for (_, s) in nested]):
        print(p + q + r)
    for (i, (p, q)) in enumerate(nested):
        print(i, p, q)
    for ([x, y], z) in zip([[1, 2], [3, 4]], [5, 6]):
        print(x, y, z)
    for ((h, *t), i) in zip([[1, 2, 3], [4, 5]], [8, 9]):
        print(h, t, i)
    for [x, y] in zip(a, b):
        print(x * y)
    print([x * y for (x, y) in zip(a, b)])
    print([i * v for (i, v) in enumerate(b) if i > 0])
    print([p + q for (p, q) in zip(a[2:], sorted(b)) if p > 3 if q > 30])
    print([x + y for row in rows for (x, y) in zip(row, row[1:])])
    print([(x, y) for (i, x) in enumerate(b) for (j, y) in enumerate(a[0:2]) if i == j])
    print({"k": [w for (_, w) in enumerate(words)]})
    print(sum([x for (x, _) in zip(a, b)]), max([i for (i, _) in enumerate(a)]))
    let x = 99
    let y = -3
    for (x, y) in zip(a, b):
        pass
    print(x, y == 40)
    let i = -5
    for (i, v) in enumerate(e):
        pass
    print(i)
    let k = 7
    let n = 0
    while n < 3:
        for (k, v) in enumerate(b[n:]):
            print(k, v)
        print("after", k)
        n += 1
    let m = [1, 2, 3]
    for (m, q) in zip(m, m):
        print(m, q)
    let bx = Box(items=[4, 5])
    for (p, q) in zip(bx.items, bx.items):
        bx.items = [0]
        print(p, q)
    print(bx.items)
    for (p, q) in zip(args(), [1]):
        print(q)
    let pairs_kept = zip(a, b)
    for p in zip(a, b):
        print(p)
    for (p, q) in pairs_kept:
        print(p, q)
    print(sorted(zip(a, b)), sorted(enumerate(b)))
    for (p, q) in sorted(zip(b, a)):
        print(p, q)

main()
"##,
        r##"1 10
2 20
3 30
4 40
10 1
20 2
30 3
40 4
2
4
6
8
10
12
1 2 1
1 3 2
1 4 3
1 5 4
1 6 5
7 1
8 2
9 3
6 p
5 q
4 r
0 101
1 102
2 103
3 104
4 105
5 106
26
6225 -1
w2 none-1
1 true
3 false
5 true
yes 0
yes 2
0 alpha1 6
1 beta2 5
alpha1! 0.5
beta2! 1.5
[1, 2] [3, 4]
[3, 4] [5]
0 [1, 2] 2
1 [3, 4] 2
2 [5] 1
10
20
30
40
1
2
3
4
.
.
.
.
0
1
2
3
10
20
30
40
6
15
0 1 (2, 3)
1 4 (5, 6)
1 2 5
3 4 6
1 [2, 3] 8
4 [5] 9
10
40
90
160
[10, 40, 90, 160]
[20, 60, 120]
[46]
[3, 7]
[(10, 1), (20, 2)]
{"k": ["alpha1", "beta2"]}
10 5
4 true
-5
0 10
1 20
2 30
3 40
after 3
0 20
1 30
2 40
after 2
0 30
1 40
after 1
1 1
2 2
3 3
4 4
5 5
[0]
1
(1, 10)
(2, 20)
(3, 30)
(4, 40)
1 10
2 20
3 30
4 40
[(1, 10), (2, 20), (3, 30), (4, 40)] [(0, 10), (1, 20), (2, 30), (3, 40)]
10 1
20 2
30 3
40 4"##,
    );
}

#[test]
fn a_write_during_the_loop_is_not_read_by_it() {
    prints(
        r##"fn poke(xs: list<int>, x: int) -> int:
    xs[2] = 900 + x
    return x

fn main():
    let a = [1, 2, 3]
    let b = [10, 20, 30]
    for (x, y) in zip(a, b):
        print(x, y)
        a[2] = 500
        b[1] = 77
        a.append(9)
        b.append(9)
    print(a, b)
    let c = [1, 2, 3]
    for (i, x) in enumerate(c):
        print(i, x)
        c[2] = 400
        c.append(9)
    print(c)
    let d = [1, 2, 3]
    print([d[2] for (x, y) in zip(d, d) if x == 1 or y == 1])
    for (x, y) in zip(d, d):
        d[1] = 5
        print(x, y)
    let rows = [[1], [2]]
    for (r, s) in zip(rows, rows):
        rows[1] = [8, 8]
        print(r, s)
    let e = [1, 2, 3]
    print([poke(e, x) for (x, y) in zip(e, e)], e)
    print([poke(e, x) + y for (i, x) in enumerate(e) for (y, z) in zip(e, e)])
    let zs = [1, 2, 3]
    for (i, z) in enumerate(zs):
        if i < 2:
            zs[i + 1] = z * 10
        print(i, z)
    print(zs)
    let ts = [ones([2]) * 1.0, ones([2]) * 2.0]
    for (t, u) in zip(ts, ts):
        ts[1] = ones([2]) * 5.0
        print(t)
    for (i, t) in enumerate(ts):
        ts[1] = ones([2]) * 6.0
        print(t)

main()
"##,
        r##"1 10
2 20
3 30
[1, 2, 500, 9, 9, 9] [10, 77, 30, 9, 9, 9]
0 1
1 2
2 3
[1, 2, 400, 9, 9, 9]
[3]
1 1
2 2
3 3
[1] [1]
[2] [2]
[1, 2, 3] [1, 2, 903]
[2, 3, 904, 3, 4, 903, 904, 905, 1805]
0 1
1 2
2 3
[1, 10, 20]
tensor([1.0, 1.0])
tensor([2.0, 2.0])
tensor([1.0, 1.0])
tensor([5.0, 5.0])"##,
    );
}

#[test]
fn a_program_function_named_zip_or_enumerate_is_called() {
    prints(
        r##"fn zip(a: list<int>, b: list<int>) -> list<(int, int)>:
    return [(b[0], a[0])]

fn enumerate(a: list<int>) -> list<(int, int)>:
    return [(7, a[0]), (8, a[0])]

fn main():
    let a = [1, 2]
    let b = [3, 4]
    for (x, y) in zip(a, b):
        print(x, y)
    for (i, y) in enumerate(a):
        print(i, y)
    print([x * 10 + y for (x, y) in zip(a, b)])

main()
"##,
        r##"3 1
7 1
8 1
[31]"##,
    );
    // a lambda and a nested function
    prints(
        r##"fn main():
    let zip = |a: list<int>, b: list<int>| [(b[0], a[0])]
    fn enumerate(a: list<int>) -> list<(int, int)>:
        return [(7, a[0])]
    let a = [1, 2]
    let b = [3, 4]
    for (x, y) in zip(a, b):
        print(x, y)
    for (i, y) in enumerate(a):
        print(i, y)
    print([x * 10 + y for (x, y) in zip(a, b)])

main()
"##,
        r##"3 1
7 1
[31]"##,
    );
}

#[test]
fn a_module_let_named_zip_or_enumerate_is_refused_as_any_call_of_it_is() {
    // The checker types the call by the `let`, which a function does not see:
    // a loop must not run the builtin in its place.
    let lets = "let zip = |a: list<int>, b: list<int>| [(100, 200)]\nlet enumerate = |a: list<int>| [(7, 8)]\n";
    for (name, body) in [
        ("zip", "fn go(a: list<int>):\n    for (x, y) in zip(a, a):\n        print(x, y)\ngo([5, 6])\n"),
        ("zip", "fn go(a: list<int>):\n    print([x + y for (x, y) in zip(a, a)])\ngo([5, 6])\n"),
        ("enumerate", "fn go(a: list<int>):\n    for (i, x) in enumerate(a):\n        print(i, x)\ngo([5, 6])\n"),
        ("enumerate", "model M:\n    fn go(self, a: list<int>):\n        for (i, x) in enumerate(a):\n            print(i, x)\nM().go([5, 6])\n"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let out = nsl(dir.path(), &format!("{lets}{body}"), &["run"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let refusal = format!("'{name}' is bound at the module's top level");
        assert!(!out.status.success() && stderr.contains(&refusal), "{body}\n{stderr}");
    }
    // At the top level the `let` is seen and called.
    prints(
        &format!("{lets}for (x, y) in zip([5], [6]):\n    print(x, y)\nfor (i, x) in enumerate([5]):\n    print(i, x)\n"),
        "100 200\n7 8",
    );
}

#[test]
fn what_a_pair_loop_walked_stays_readable() {
    // Walked names rebound, containers that held a walked list given another,
    // elements kept after their lists are freed, and elements replaced while
    // the loop runs. The output is what the list of pairs gave.
    prints(
        r##"struct Box:
    items: list<str>

fn churn() -> int:
    let n = 0
    for i in range(50):
        let a = "zz" + str(i)
        let b = [i, i, i, i]
        let c = "yyyyyyyy" + str(i)
        n += len(a) + len(c) + b[0] - b[1]
    return n

fn names(p: str) -> list<str>:
    return [p + str(i) for i in range(3)]

fn walked_name_rebound() -> int:
    let a = names("a")
    let b = names("b")
    let last = ""
    for (x, y) in zip(a, b):
        a = names("c")
        b = []
        print(churn(), x, y)
        last = x + y
    print(churn(), last, a, b)
    return 0

fn walked_rows_rebound() -> int:
    let rows = [[1, 2], [3, 4]]
    for (i, r) in enumerate(rows):
        rows = [[7, 7, 7]]
        print(churn(), i, r)
    print(rows)
    return 0

fn element_of_a_container_replaced() -> int:
    let rows = [names("r"), names("s")]
    for (x, y) in zip(rows[0], rows[1]):
        rows[0] = names("t")
        rows[1] = []
        print(churn(), x, y)
    print(rows)
    let d = {"a": names("d"), "b": names("e")}
    for (x, y) in zip(d["a"], d["b"]):
        d["a"] = names("f")
        d["b"] = []
        print(churn(), x, y)
    print(d)
    let box = Box(items=names("g"))
    for (i, x) in enumerate(box.items):
        box.items = names("h")
        print(churn(), i, x)
    print(box.items)
    return 0

fn first_row() -> list<int>:
    for (r, s) in zip([[i, i + 1] for i in range(3)], [[i] for i in range(9)]):
        if s[0] == 0:
            return r
    return []

fn second_of(xs: list<list<int>>) -> list<int>:
    for (i, r) in enumerate(xs[0:3]):
        if i == 1:
            return r
    return []

fn a_name_from_fresh_lists(n: int) -> str:
    for (p, q) in zip(names("m"), "one two three".split(" ")):
        for (i, w) in enumerate(names(q)):
            if i == n:
                return w + p
    return "none"

fn kept_after_the_lists_die() -> int:
    let outer: list<list<int>> = []
    let words: list<str> = []
    let d = {"k": [0]}
    let last = [0]
    for (r, w) in zip([[i, i * 2] for i in range(4)], names("w")):
        outer.append(r)
        words.append(w)
        d["k"] = r
        last = r
    for (r, _) in zip([[50 + i] for i in range(4)], [1, 2]):
        outer.append(r)
    for (_, r) in enumerate([[70 + i] for i in range(3)]):
        outer.append(r)
        break
    let box = Box(items=[])
    for (w, _) in zip(names("z"), [1]):
        box = Box(items=[w])
    let a = first_row()
    let b = second_of([[1], [2], [3], [4]])
    let c = a_name_from_fresh_lists(1)
    print(churn())
    print(outer)
    print(words)
    print(d)
    print(last)
    print(box.items)
    print(a)
    print(b)
    print(c)
    return 0

fn replaced_while_walked() -> int:
    let xs: list<list<int>> = []
    for i in range(4):
        xs.append([i, i])
    let seen: list<list<int>> = []
    for (r, s) in zip(xs, xs[1:]):
        xs[0] = [100]
        xs[1] = [101]
        xs[2] = [102]
        xs[3] = [103]
        print(churn(), r, s)
        seen.append(r)
        seen.append(s)
    print(seen)
    print(xs)
    return 0

fn tensor_elements_replaced() -> int:
    let ts = [ones([2]) * 1.0, ones([2]) * 2.0, ones([2]) * 3.0]
    let us = [ones([2]) * 4.0, ones([2]) * 5.0, ones([2]) * 6.0]
    for (i, t) in enumerate(ts):
        ts[i] = ones([2]) * 9.0
        print(churn())
        print(t)
    for (t, u) in zip(us, us):
        us[0] = ones([2]) * 7.0
        us[2] = ones([2]) * 8.0
        print(churn())
        print(t)
        print(u)
    print(ts[2])
    print(us[2])
    return 0

fn tensors_kept_from_fresh_lists() -> int:
    let scale = [1.0, 2.0, 3.0]
    let kept = [zeros([2])]
    let last = zeros([2])
    for (i, t) in enumerate([ones([2]) * v for v in scale]):
        kept.append(t)
        last = t
    for (t, _) in zip([ones([2]) * (v + 10.0) for v in scale], [1]):
        kept.append(t)
    let shared = ones([2]) * 5.0
    for (t, u) in zip([shared, shared], [shared * 2.0]):
        kept.append(t)
        kept.append(u)
    shared = ones([2]) * 6.0
    print(churn())
    for t in kept:
        print(t)
    print(last)
    print(shared)
    return 0

fn strs_sorted() -> int:
    let words = names("q")
    let last = ""
    for (a, b) in zip(sorted(words), reversed(words)):
        words = []
        last = a + b
        print(churn(), a, b)
    print(last, words)
    return 0

walked_name_rebound()
walked_rows_rebound()
element_of_a_container_replaced()
kept_after_the_lists_die()
replaced_while_walked()
tensor_elements_replaced()
tensors_kept_from_fresh_lists()
strs_sorted()
"##,
        r##"680 a0 b0
680 a1 b1
680 a2 b2
680 a2b2 ["c0", "c1", "c2"] []
680 0 [1, 2]
680 1 [3, 4]
[[7, 7, 7]]
680 r0 s0
680 r1 s1
680 r2 s2
[["t0", "t1", "t2"], []]
680 d0 e0
680 d1 e1
680 d2 e2
{"a": ["f0", "f1", "f2"], "b": []}
680 0 g0
680 1 g1
680 2 g2
["h0", "h1", "h2"]
680
[[0, 0], [1, 2], [2, 4], [50], [51], [70]]
["w0", "w1", "w2"]
{"k": [2, 4]}
[2, 4]
["z0"]
[0, 1]
[2]
one1m0
680 [0, 0] [1, 1]
680 [1, 1] [2, 2]
680 [2, 2] [3, 3]
[[0, 0], [1, 1], [1, 1], [2, 2], [2, 2], [3, 3]]
[[100], [101], [102], [103]]
680
tensor([1.0, 1.0])
680
tensor([2.0, 2.0])
680
tensor([3.0, 3.0])
680
tensor([4.0, 4.0])
tensor([4.0, 4.0])
680
tensor([5.0, 5.0])
tensor([5.0, 5.0])
680
tensor([6.0, 6.0])
tensor([6.0, 6.0])
tensor([9.0, 9.0])
tensor([8.0, 8.0])
680
tensor([0.0, 0.0])
tensor([1.0, 1.0])
tensor([2.0, 2.0])
tensor([3.0, 3.0])
tensor([11.0, 11.0])
tensor([5.0, 5.0])
tensor([10.0, 10.0])
tensor([3.0, 3.0])
tensor([6.0, 6.0])
680 q0 q2
680 q1 q1
680 q2 q0
q2q0 []"##,
    );
}

#[test]
#[cfg(target_os = "linux")]
fn pair_loops_make_no_pairs() {
    // The pairs of these loops came to more than 1 GB, never freed, the lists
    // sliced for them to more than 40 MB, and the copies of the walked names,
    // were they left behind, to more than 500 MB.
    let source = r##"fn first(a: List<int>) -> int:
    for (x, y) in zip(a[1:], a[0:]):
        for (i, v) in enumerate(a[2:]):
            return x + y + i + v
    return 0

fn head(a: List<int>) -> int:
    for (x, y) in zip(a, a):
        for (i, v) in enumerate(a):
            return x + y + i + v
    return 0

fn main():
    let a = [i for i in range(100000)]
    let rows = [a[0:1000] for _ in range(20)]
    let total = 0
    for r in range(20):
        for (x, y) in zip(a, a):
            total += x - y
        for (i, v) in enumerate(a):
            total += v - i
        total += len([x for (x, y) in zip(a, a) if x < 0])
        for (x, y) in zip(a[0:], a[1:]):
            total += y - x
        for row in rows:
            for (x, y) in zip(row, row[1:]):
                total += y - x
        total += first(a)
    for r in range(200):
        total += head(a)
        for (x, y) in zip(a, a):
            break
    print(total)
    print("done")

main()
"##;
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
