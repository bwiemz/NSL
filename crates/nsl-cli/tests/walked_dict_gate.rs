//! A dict of numbers, bools or strings that a `for` or a comprehension walks
//! is freed when the `let` runs again and when the function returns, as one
//! that is only read by key is: a `let` binds it to a `{...}` written there,
//! and nothing else is given it. Each such dict used to stay allocated until
//! the program exited.
//!
//! Its keys are freed with it. A loop is handed an interned copy of each, which
//! lasts as long as the process, so the loop variable may be kept anywhere.
//!
//! Freeing too much is the worse failure, so most of this file is programs
//! that keep a key, or the dict, and then drop the name it came from. They run
//! with `MALLOC_PERTURB_`, under which freed memory is overwritten.
//!
//! The memory tests run a built program under an address-space limit that it
//! can only meet when the dicts are freed.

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
    assert_eq!(stdout.trim_end(), expected, "program:\n{source}");
}

/// Build `source` and run it with 150 MB of address space. One thread and one
/// allocator arena keep the baseline far below that on any machine.
#[cfg(target_os = "linux")]
#[track_caller]
fn runs_in_150_mb(source: &str, expected: &str) {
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
        out.status.success() && String::from_utf8_lossy(&out.stdout).trim_end() == expected,
        "{:?}\n{}\n{}\nprogram:\n{source}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// `return d` hands the dict to the caller, walked or not.
#[test]
fn a_walked_dict_that_is_returned_is_not_freed() {
    prints(
        r#"fn build(n: int) -> dict<str, int>:
    for i in range(n):
        let d = {}
        d["k" + str(i)] = i
        for k in d:
            print(k)
        if i == n - 1:
            return d
    let e = {}
    e["z"] = 0
    return e

fn once() -> dict<str, int>:
    let d = {}
    d["a"] = 1
    for k in d:
        print(k)
    return (d)

fn main():
    let r = build(3)
    let s = once()
    let junk = "z" + str(3)
    print(r["k2"])
    print(r)
    print(s["a"])
    print(s)
"#,
        r#"k0
k1
k2
a
2
{"k2": 2}
1
{"a": 1}"#,
    );
}

/// Kept after the loop, returned, appended, passed through `str` and an
/// f-string, put in a tuple, struct or dict, and captured.
#[test]
fn a_key_outlives_the_dict_it_came_from() {
    prints(
        r#"struct Tag:
    name: str

fn winner(steps: int) -> str:
    let best = ""
    let top = "top" + str(0)
    for step in range(steps):
        let d = {}
        d["key" + str(step)] = step + 1
        d["other" + str(step)] = step
        for k in d:
            if d[k] > step:
                best = k
                top = k
        print(best + " " + top)
    return top

fn after_the_loop():
    let k = "before"
    let kept = []
    for step in range(3):
        let d = {}
        d["o" + str(step)] = 1
        for k in d:
            kept.append(k)
        print(k)
    print(kept)

fn first_key(n: int) -> str:
    let d = {}
    d["first" + str(n)] = n
    d["second" + str(n)] = n
    for k in d:
        return k
    return "none"

fn passed_through():
    let kept = []
    for step in range(3):
        let d = {}
        d["p" + str(step)] = step
        for k in d:
            let s = str(k)
            let t = f"{k}"
            kept.append(t)
            s += "!"
            kept.append(s)
    print(kept)

fn held_in_containers():
    let pairs = []
    let tags = []
    let seen = {}
    for step in range(3):
        let d = {}
        d["c" + str(step)] = step
        for k in d:
            pairs.append((k, d[k]))
            tags.append(Tag(name=k))
            seen[str(step)] = k
    for (k, v) in pairs:
        print(k + str(v))
    for t in tags:
        print(t.name)
    print(seen)

fn getter(n: int) -> () -> str:
    let d = {}
    d["cap" + str(n)] = n
    for k in d:
        return || k
    return || "none"

fn main():
    let w = winner(3)
    let junk = "j" + str(123456)
    print(w)
    after_the_loop()
    let a = first_key(1)
    let b = first_key(2)
    print(a + " " + b)
    passed_through()
    held_in_containers()
    let g = getter(1)
    let h = getter(2)
    print(g())
    print(h())
"#,
        r#"key0 key0
key1 key1
key2 key2
key2
o0
o1
o2
["o0", "o1", "o2"]
first1 first2
["p0", "p0!", "p1", "p1!", "p2", "p2!"]
c00
c11
c22
c0
c1
c2
{"0": "c0", "1": "c1", "2": "c2"}
cap1
cap2"#,
    );
}

/// Grown while walked, and bound or assigned again inside its own loop, or
/// between two walks of it, and walked inside a walk of itself.
#[test]
fn a_dict_may_change_while_it_is_walked() {
    prints(
        r#"fn grown():
    for step in range(3):
        let d = {}
        d["a" + str(step)] = 1
        d["b" + str(step)] = 2
        for k in d:
            d[k] = d[k] + 10
            d[k + "x"] = d[k]
            for i in range(20):
                d[k + str(i)] = i
            print(k)
        print(len(d))

fn bound_again_inside():
    let d = {}
    d["a"] = 1
    d["b"] = 2
    for k in d:
        let d = {}
        d[k + "!"] = 3
        print(d)
    print(d)

fn assigned_inside():
    let d = {}
    d["a"] = 1
    d["b"] = 2
    for k in d:
        d = {}
        d[k + "?"] = 4
        print(d)
    print(d)

fn assigned_between_walks():
    let d = {"s": 0}
    let kept: List<str> = []
    for step in range(3):
        for k in d:
            kept.append(k)
        d = {}
        d["s" + str(step)] = step
    print(kept)
    print(d)

fn walked_twice_over():
    for step in range(3):
        let d = {}
        d["p" + str(step)] = 1
        d["q" + str(step)] = 2
        let out = ""
        for a in d:
            for b in d:
                out = out + a + b + ";"
        print(out)

fn main():
    grown()
    bound_again_inside()
    assigned_inside()
    assigned_between_walks()
    walked_twice_over()
"#,
        r#"a0
b0
44
a1
b1
44
a2
b2
44
{"a!": 3}
{"b!": 3}
{"b!": 3}
{"a?": 4}
{"b?": 4}
{"b?": 4}
["s", "s0", "s1"]
{"s2": 2}
p0p0;p0q0;q0p0;q0q0;
p1p1;p1q1;q1p1;q1q1;
p2p2;p2q2;q2p2;q2q2;"#,
    );
}

/// Made again each step of an outer loop, with the best key of one step used
/// in the next.
#[test]
fn a_dict_made_and_walked_each_step_gives_the_same_keys() {
    prints(
        r#"fn run():
    let words = ["low", "lower", "lowest", "newer", "wider"]
    let best = ""
    let history = []
    for step in range(6):
        let pairs = {}
        for w in words:
            for i in range(len(w) - 1):
                let p = w[i] + w[i + 1]
                if p in pairs:
                    pairs[p] += 1
                else:
                    pairs[p] = 1
        history.append(best)
        let top = 0
        best = ""
        for k in pairs:
            if pairs[k] > top:
                top = pairs[k]
                best = k
        print(f"{step} {best} {top} {len(pairs)}")
        words = [w.replace(best, str(step)) for w in words]
    print(history)
    print(words)

fn main():
    run()
"#,
        r#"0 lo 3 11
1 0w 3 10
2 er 3 10
3 12 1 10
4 1e 1 9
5 4s 1 8
["", "lo", "0w", "er", "12", "1e"]
["1", "3", "5t", "new2", "wid2"]"#,
    );
}

/// The list a comprehension makes of the keys outlives the dict.
#[test]
fn a_comprehension_over_a_dict_keeps_its_keys() {
    prints(
        r#"fn names(n: int) -> List<str>:
    let d = {}
    d["a" + str(n)] = 1
    d["b" + str(n)] = 2
    let all = [k for k in d]
    print([k + "!" for k in d if d[k] > 1])
    return all

fn kept() -> List<List<str>>:
    let out = []
    for step in range(3):
        let d = {}
        d["r" + str(step)] = step
        d["s" + str(step)] = step
        let ks = [k for k in d]
        out.append(ks)
    return out

fn first(n: int) -> str:
    let d = {}
    d["only" + str(n)] = n
    return [k for k in d][0]

fn main():
    let a = names(1)
    let b = names(2)
    let c = kept()
    let e = first(1)
    let f = first(2)
    let junk = ["j" + str(1), "j" + str(2)]
    print(a)
    print(b)
    print(c)
    print(e + " " + f)
"#,
        r#"["b1!"]
["b2!"]
["a1", "b1"]
["a2", "b2"]
[["r0", "s0"], ["r1", "s1"], ["r2", "s2"]]
only1 only2"#,
    );
}

/// Walked dicts of lists and tensors (`topk`'s among them), dicts whose values
/// are kept, and walked dicts that something else holds.
#[test]
fn other_walked_dicts_read_as_before() {
    prints(
        r#"fn lists():
    let rows = []
    for step in range(3):
        let d = {}
        d["r" + str(step)] = [step, step + 1]
        for k in d:
            rows.append(d[k])
    print(rows)

fn tensors():
    let kept = []
    for step in range(3):
        let d = {}
        d["t" + str(step)] = ones([2]) * float(step)
        for k in d:
            kept.append(d[k])
    for t in kept:
        print(t)

fn swept():
    let x = full([4], 2.0)
    for step in range(3):
        let r = topk(x, 2)
        for name in r:
            print(name)

fn strs() -> List<str>:
    let kept = []
    for step in range(3):
        let d = {}
        d["a"] = "v" + str(step)
        for k in d:
            kept.append(d[k])
    return kept

fn kept_dicts():
    let dicts = []
    let sizes = []
    let other: dict<str, int> = {"x": 0}
    for step in range(3):
        let d = {}
        d["e" + str(step)] = step
        for k in d:
            print(k)
        dicts.append(d)
        let f = {}
        f["f" + str(step)] = step
        for k in f:
            print(k)
        other = f
        let g = {}
        g["g" + str(step)] = step
        for k in g:
            print(k)
        sizes.append(|| len(g))
    print(dicts)
    print(other)
    for size in sizes:
        print(size())

fn main():
    lists()
    tensors()
    swept()
    let s = strs()
    let junk = "j" + str(1)
    print(s)
    kept_dicts()
"#,
        r#"[[0, 1], [1, 2], [2, 3]]
tensor([0.0, 0.0])
tensor([1.0, 1.0])
tensor([2.0, 2.0])
values
indices
values
indices
values
indices
["v0", "v1", "v2"]
e0
f0
g0
e1
f1
g1
e2
f2
g2
[{"e0": 0}, {"e1": 1}, {"e2": 2}]
{"f2": 2}
1
1
1"#,
    );
}

/// Walked dicts that are not freed: one a function returned to its caller, one
/// given to a function that keeps it or keeps nothing, and one bound to a
/// second name. They read the same.
#[test]
fn a_walked_dict_from_a_call_or_handed_on_reads_as_before() {
    prints(
        r#"fn make(i: int) -> dict<str, int>:
    let d = {}
    d["m" + str(i)] = i
    return d

fn keep(all: List<dict<str, int>>, d: dict<str, int>):
    all.append(d)

fn count(d: dict<str, int>) -> int:
    return len(d)

fn main():
    let kept = []
    for step in range(3):
        let made = make(step)
        for k in made:
            print(k + " " + str(made[k]))
        let d = {}
        d["g" + str(step)] = step
        for k in d:
            print(k + " " + str(count(d)))
        keep(kept, d)
        let e = {}
        e["a" + str(step)] = step
        let other = e
        for k in e:
            print(k)
        kept.append(other)
        kept.append(made)
    let junk = "j" + str(1)
    print(kept)
"#,
        r#"m0 0
g0 1
a0
m1 1
g1 1
a1
m2 2
g2 1
a2
[{"g0": 0}, {"a0": 0}, {"m0": 0}, {"g1": 1}, {"a1": 1}, {"m1": 1}, {"g2": 2}, {"a2": 2}, {"m2": 2}]"#,
    );
}

/// `for k in (d)` is not a walk by name, so it keeps the dict.
#[test]
fn a_dict_walked_in_parentheses_reads_as_before() {
    prints(
        r#"fn first(n: int) -> str:
    let d = {}
    d["p" + str(n)] = n
    for k in (d):
        print(k + " " + str(d[k]))
    return [k for k in (d)][0]

fn main():
    let a = first(1)
    let b = first(2)
    let junk = "j" + str(1)
    print(a + " " + b)
"#,
        r#"p1 1
p2 2
p1 p2"#,
    );
}

/// Keys kept in an outer variable, a list, a return value, a struct, a tuple, a
/// dict and a closure, and read after their dict is freed or bound again.
#[test]
fn keys_are_read_after_their_dict_is_freed_or_bound_again() {
    prints(
        r#"struct Tag:
    name: str

fn names(d: dict<str, int>, out: list<str>):
    for k in d:
        out.append(k)

fn mk(i: int) -> dict<str, int>:
    let d = {}
    d["made " + str(i)] = i
    d["shared"] = i
    return d

fn last_key(i: int) -> str:
    let d = {}
    d["first " + str(i)] = i
    d["last " + str(i)] = i
    let last = ""
    for k in d:
        last = k
    return last

fn early_key(i: int) -> str:
    let d = {"early " + str(i): i, "shared": i}
    for k in d:
        return k
    return ""

fn all_keys(i: int) -> list<str>:
    let d = {"comp " + str(i): i, "shared": i}
    return [k for k in d]

fn assigned_after_lending(out: list<str>):
    for i in range(3):
        let d = mk(i)
        names(d, out)
        d = mk(i + 10)
        names(d, out)
        print(d["shared"] + len(d))

fn outer_variable():
    let best = ""
    let seen: list<str> = []
    for i in range(3):
        let d = mk(i + 20)
        for k in d:
            if k != "shared":
                best = k
            seen.append(k)
        print(best)
    print(seen)

fn holders():
    let tags = []
    let pairs = []
    let by_step = {}
    let getter = || "none"
    for i in range(3):
        let d = {"held " + str(i): i}
        for k in d:
            tags.append(Tag(name=k))
            pairs.append((k, d[k]))
            by_step[str(i)] = k
            getter = || k
    for t in tags:
        print(t.name)
    print(pairs)
    print(by_step)
    print(getter())

fn grown_and_walked_again():
    let kept: list<str> = []
    for i in range(3):
        let d = {}
        d["g " + str(i)] = i
        d["shared"] = i
        for k in d:
            kept.append(k)
        for j in range(10):
            d["more " + str(j)] = j
        d["shared"] = d["shared"] + 1
        print(d["shared"] + d["g " + str(i)] + len(d))
        for k in d:
            if k != "shared" and d[k] == i:
                kept.append(k)
        for k in d:
            d[k] = d[k] + 1
        print(d["more 9"] + d["shared"])
    print(kept)

fn key_of_another_dict():
    let totals = {}
    for i in range(3):
        let d = {"shared": i, "other " + str(i): i}
        for k in d:
            if k in totals:
                totals[k] += 1
            else:
                totals[k] = 1
    print(totals)

fn main():
    let out: list<str> = []
    assigned_after_lending(out)
    let a = last_key(1)
    let b = last_key(2)
    let c = early_key(3)
    let e = all_keys(4)
    let f = all_keys(5)
    outer_variable()
    holders()
    grown_and_walked_again()
    key_of_another_dict()
    let junk: list<str> = []
    for i in range(200):
        junk.append("junk " + str(i))
    print(out)
    print(a + ", " + b + ", " + c)
    print(e)
    print(f)

main()
"#,
        r#"12
13
14
made 20
made 21
made 22
["made 20", "shared", "made 21", "shared", "made 22", "shared"]
held 0
held 1
held 2
[("held 0", 0), ("held 1", 1), ("held 2", 2)]
{"0": "held 0", "1": "held 1", "2": "held 2"}
held 2
13
12
15
13
17
14
["g 0", "shared", "g 0", "more 0", "g 1", "shared", "g 1", "more 1", "g 2", "shared", "g 2", "more 2"]
{"shared": 3, "other 0": 1, "other 1": 1, "other 2": 1}
["made 0", "shared", "made 10", "shared", "made 1", "shared", "made 11", "shared", "made 2", "shared", "made 12", "shared"]
last 1, last 2, early 3
["comp 4", "shared"]
["comp 5", "shared"]"#,
    );
}

/// A batch of a `DataLoader` is a dict that is freed at the end of its step,
/// its keys with it. A key kept from a walk of one read freed memory.
#[test]
fn a_key_of_a_batch_outlives_the_batch() {
    prints(
        r#"model M:
    w: Tensor = ones([4, 1])

fn names(d: dict<str, Tensor>, out: list<str>):
    for k in d:
        out.append(k)

let m = M()
let l = DataLoader(arange(0, 20), batch_size=2, seq_len=4)
let walked: list<str> = []
for b in l:
    for k in b:
        walked.append(k)
let lent: list<str> = []
for b in l:
    names(b, lent)
let trained: list<str> = []
train(model = m, epochs = 1):
    optimizer: SGD(lr = 0.0001)
    step(batch):
        for k in batch:
            trained.append(k)
        let loss = mean(m.w)
let junk: list<str> = []
for i in range(100):
    junk.append("junk " + str(i))
print(walked)
print(lent)
print(trained)
"#,
        r#"["input_ids", "labels", "input_ids", "labels"]
["input_ids", "labels", "input_ids", "labels"]
["input_ids", "labels", "input_ids", "labels"]"#,
    );
}

/// What else the code may do with a walked dict and still have it freed: look
/// a key up and set one, `in`, `len`, `print` and making a string of it.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_bounded_for_a_walked_dict_that_is_otherwise_only_read() {
    runs_in_150_mb(
        r#"fn main():
    let total = 0
    for i in range(1000000):
        let d = {"a": i}
        if "a" in d:
            d["a"] += 1
        d["a"] = d["a"] + 1
        for k in d:
            total = total + d[k] + len(d)
        if total < 0:
            print(d)
            print(str(d) + f"{d}")
    print(total)
"#,
        "500002500000",
    );
}

/// A dict walked by `for`, in a function that returns early out of the walk and
/// in a loop.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_bounded_for_dicts_walked_by_for() {
    runs_in_150_mb(
        r#"fn count(i: int) -> int:
    let d = {}
    d["k"] = i
    for k in d:
        if i % 2 == 0:
            return d[k]
    return len(d)

fn main():
    let total = 0
    for i in range(500000):
        total = total + count(i)
        let e = {}
        e["a"] = i
        for k in e:
            total = total + e[k]
    print(total)
"#,
        "187499750000",
    );
}

/// The same for a dict a comprehension walks.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_bounded_for_dicts_walked_by_a_comprehension() {
    runs_in_150_mb(
        r#"fn main():
    let total = 0
    for i in range(1000000):
        let d = {}
        d["a"] = i
        let names = [k for k in d]
        total = total + len(names) + d["a"]
    print(total)
"#,
        "500000500000",
    );
}

/// The keys of a walked dict go with it: each step used to keep one.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_bounded_for_the_keys_of_walked_dicts() {
    runs_in_150_mb(
        r#"fn main():
    let total = 0
    for i in range(2000000):
        let d = {"a rather long key, one whose leak would show soon enough if it were kept": i}
        for k in d:
            total += d[k]
    print(total)
main()
"#,
        "1999999000000",
    );
}
