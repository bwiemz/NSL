//! A str made for one use, as in `if w.lower() == "the"`, `counts[w.upper()]`
//! or `int(str(i))`, is freed once that use has read it. Each used to stay
//! allocated until the program exited.
//!
//! Freeing a str somebody else holds is far worse, so half of this file is
//! programs whose strs are held in a list, a dict, a field, a closure or
//! another name while the same uses read them. They allocate other strs
//! before reading them back and run with `MALLOC_PERTURB_`, under which freed
//! memory is overwritten at once.
//!
//! The memory tests run a built program under an address-space limit that it
//! can only meet when the strs are freed.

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

/// Allocates and drops strs, so that freed memory is handed out again before a
/// value that should still be alive is read.
const CHURN: &str = r##"fn churn() -> int:
    let n = 0
    for i in range(50):
        let a = "zz" + str(i)
        let b = "yyyyyyyy" + str(i)
        n += len(a) + len(b)
    return n

"##;

/// Run `body` after `churn` and compare what it prints.
#[track_caller]
fn prints_after_churn(body: &str, expected: &str) {
    prints_in(tempfile::tempdir().unwrap().path(), body, expected);
}

/// The same, run in `dir`.
#[track_caller]
fn prints_in(dir: &Path, body: &str, expected: &str) {
    let source = format!("{CHURN}{body}");
    let out = nsl(dir, &source, &["run"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{:?}\n{stdout}\n{}\nprogram:\n{source}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(stdout.trim_end(), expected.trim_end(), "program:\n{source}");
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

/// Every use below reads a str that something else holds, or one copied from
/// it, and the str is read again at the end.
#[test]
fn a_str_that_is_held_survives_the_uses_that_read_it() {
    prints_after_churn(
        r##"struct Person:
    name: str

fn same(s: str) -> str:
    return s

fn f():
    let xs = ["a" + str(1), "2" + str(3), "C" + str(4)]
    let d: Dict<str, str> = {}
    d["k" + str(1)] = "v" + str(1)
    let p = Person(name="n" + str(1))
    let keep = "x" + str(1)
    let other = keep
    let blank = ""
    let g = |n: int| keep + "!"
    print(xs[0] == "a1", xs[1] < "z", "a" in xs[0], xs[0] in xs, xs[0] in "a1a1")
    print(len(xs[0]), int(xs[1]), float(xs[1]), len(p.name), p.name == "n1")
    print(len(str(keep)), str(keep) == "x1", f"{keep}" == "x1")
    print(len(keep if blank == "" else other), (keep if len(keep) > 1 else blank) in d, (keep) == other)
    print(len(same(keep)), same(keep) == "x1", g(1) == "x1!", d["k1"] == "v1")
    print(xs[2].lower(), d["k1"].upper(), str(keep).upper(), "".join([keep]), keep * 1)
    print(keep[0], keep[-1], keep[0:2], str(keep)[1], f"{keep}"[0:1])
    print(keep.replace(keep, keep), (keep * 2).split(keep), "-".join(xs).find(keep))
    print(keep.startswith(keep), p.name.endswith(str(keep)), int(str(xs[1])))
    print(churn())
    print(xs)
    print(d)
    print(p.name, keep, other, g(1), blank)

f()
"##,
        r##"true true true true true
2 23 23 2 true
2 true true
2 false true
2 true true true
c4 V1 X1 x1 x1
x 1 x1 1 x
x1 ["", "", ""] -1
true false 23
680
["a1", "23", "C4"]
{"k1": "v1"}
n1 x1 x1 x1!"##,
    );
}

/// A dict copies a key, so a key made for a store or a lookup is freed, and
/// one a variable holds is not.
#[test]
fn a_dict_keeps_its_own_copy_of_a_temporary_key() {
    prints_after_churn(
        r##"fn f():
    let line = "Ab,Cd"
    let keep = "k" + str(1)
    let d = {line.lower(): 1, (keep): 2, keep.upper(): 3}
    d[line.upper()] = 4
    d[line.upper()] += 5
    d[keep + "x"] = 6
    d[keep] += 10
    let total = d[line.lower()] + d[keep.upper()] + d[keep + "x"]
    let found = line.lower() in d
    let words: Dict<str, str> = {}
    words[line.lower()] = line.lower()
    words[str(7)] = keep
    print(churn())
    print(total, found)
    print(d)
    print(words)
    for k in words:
        print(k, words[k])
    print(keep, line)

f()
"##,
        r##"680
10 true
{"ab,cd": 1, "k1": 12, "K1": 3, "AB,CD": 9, "k1x": 6}
{"ab,cd": "ab,cd", "7": "k1"}
ab,cd ab,cd
7 k1
k1 Ab,Cd"##,
    );
}

/// A file with a zero byte in it: the str ends there, and freeing it must give
/// back what it took. The file is large enough for its buffer to be kept for
/// reuse by size.
#[test]
fn a_file_with_a_zero_byte_reads_as_the_str_before_it() {
    let dir = tempfile::tempdir().unwrap();
    let mut contents = b"abc\0".to_vec();
    contents.resize(2 << 20, b'x');
    std::fs::write(dir.path().join("zero.bin"), contents).unwrap();
    prints_in(
        dir.path(),
        r##"fn f():
    write_file("ab" + ".txt", "ab" * 2)
    let before = read_file("ab.txt")
    let n = 0
    let kept: List<str> = []
    for i in range(20):
        n += len(read_file("zero.bin"))
        let t = read_file("zero.bin")
        if i % 10 == 0:
            kept.append(read_file("ab.txt"))
        n += len(t)
    print(churn())
    print(before, n, kept)
    print(file_exists("ab" + ".txt"), file_exists("no" + ".txt"))

f()
"##,
        r##"680
abab 120 ["abab", "abab"]
true false"##,
    );
}

/// A str bound to a name from `read_file` is released when the name is bound
/// again, unless something else holds it by then.
#[test]
fn a_file_read_into_a_name_survives_where_it_is_kept() {
    prints_after_churn(
        r##"fn last(path: str) -> str:
    let t = read_file(path)
    t = read_file(path)
    return t

fn f():
    write_file("one.txt", "one")
    write_file("two.txt", "two")
    let paths = ["one" + ".txt", "two" + ".txt"]
    let held: List<str> = []
    let t = read_file(paths[0])
    held.append(t)
    t = read_file(paths[1])
    let alias = t
    t = read_file(paths[0])
    let d = {read_file(paths[1]): 1}
    let r = last(paths[1])
    print(churn())
    print(held, alias, t, r, d, paths)

f()
"##,
        r##"680
["one"] two one two {"two": 1} ["one.txt", "two.txt"]"##,
    );
}

/// `len`, `join` and `in` free the list they are given when the expression
/// made it for them. What the list holds goes with it only where nothing else
/// can reach it: the parts of a `split` and the new strs of a comprehension.
/// A nested function called `read_file` hands back whatever it likes: the
/// caller's str, a literal, a number. A name bound to its result owns none of
/// them.
#[test]
fn a_nested_function_named_read_file_is_not_the_builtin() {
    prints_after_churn(
        r##"fn echo(p: str) -> int:
    fn read_file(x: str) -> str:
        return x
    let t = read_file(p)
    print(t)
    return len(read_file(p))

fn fixed():
    fn read_file(x: str) -> str:
        return "a static literal"
    let t = read_file("q")
    print(t)

fn number(p: str):
    fn read_file(x: str) -> int:
        return len(x)
    let n = read_file(p)
    print(n)

fn again(p: str):
    fn read_file(x: str, n: int) -> str:
        if n > 0:
            let t = read_file(x, n - 1)
            print(t)
        return x
    let u = read_file(p, 1)
    print(u)

fn arm(p: str, nested: bool):
    if nested:
        fn read_file(x: str) -> str:
            return x
        let t = read_file(p)
        print(t)
    let u = read_file("held.txt")
    print(u)

model M():
    fn run(self, p: str) -> int:
        fn read_file(x: str) -> str:
            return x
        let t = read_file(p)
        print(t)
        return 0

let s = "abc" + "def"
write_file("held.txt", "from a file")
print(echo(s))
print(churn(), s)
fixed()
fixed()
number(s)
print(churn(), s)
again(s)
print(churn(), s)
arm(s, true)
arm(s, false)
print(churn(), s)
let m = M()
let ran = m.run(s)
print(churn(), s)
if true:
    fn read_file(x: str) -> str:
        return x
    let i = 0
    while i < 2:
        let t = read_file(s)
        print(t)
        i += 1
print(churn(), s)
"##,
        r##"abcdef
6
680 abcdef
a static literal
a static literal
6
680 abcdef
abcdef
abcdef
680 abcdef
abcdef
from a file
from a file
680 abcdef
abcdef
680 abcdef
abcdef
abcdef
680 abcdef"##,
    );
}

#[test]
fn a_list_that_is_held_survives_len_join_and_in() {
    prints_after_churn(
        r##"struct Bag:
    parts: List<str>

fn same(s: str) -> str:
    return s

fn lookup(d: Dict<str, List<str>>) -> List<str>:
    return d["k"]

fn f():
    let line = "Ab Cd Ef"
    let words = line.split()
    let a = "a" + str(1)
    let b = "b" + str(2)
    let d = {"k": [a, b]}
    let bag = Bag(parts=[b, a])
    let all = [line.split()]
    print(len(words), len([w for w in words]), len([str(w) for w in words]))
    print(len([f"{w}" for w in words]), len([same(w) for w in words]), len(words[0:2]))
    print("+".join([a, b]), a in [a, b], b in [w for w in words], len((words)))
    print("+".join(reversed(words)), "".join(sorted([b, a])), "".join(lookup(d)))
    print("".join(d["k"]), len(lookup(d)), "".join(bag.parts), len(all[0]), "Cd" in all[0])
    print("-".join([w.upper() for w in words]), "".join([w if w == "Ab" else w.lower() for w in words]))
    print(len(line.split()), "Cd" in line.split(), "|".join((line.split(" "))), len([line.split()]))
    print(churn())
    print(words, a, b)
    print(d, bag.parts, all)

f()
"##,
        r##"3 3 3
3 3 2
a1+b2 true false 3
Ef+Cd+Ab a1b2 a1b2
a1b2 2 b2a1 3 true
AB-CD-EF Abcdef
3 true Ab|Cd|Ef 1
680
["Ab", "Cd", "Ef"] a1 b2
{"k": ["a1", "b2"]} ["b2", "a1"] [["Ab", "Cd", "Ef"]]"##,
    );
}

#[cfg(target_os = "linux")]
#[test]
fn lists_made_for_len_join_and_in_are_freed() {
    runs_in_150_mb(
        r##"fn run():
    let line = "Alpha,Beta,Gamma,Delta"
    let words = line.split(",")
    let total = 0
    for i in range(300000):
        total += len(line.split(","))
        total += len("-".join(line.split(",")))
        total += len(" ".join(["a", "b", "c"]))
        total += len("".join([w.lower() for w in words]))
        total += len([w for w in words]) + len([j * 2 for j in range(10)])
        if "Beta" in line.split(","):
            total += 1
        if str(i) in [str(j) for j in range(3)]:
            total += 1
        if "zz" in ["aa", "bb"]:
            total += 1
    print(total)

run()
print("done")
"##,
    );
}

#[cfg(target_os = "linux")]
#[test]
fn strs_made_for_a_test_are_freed() {
    runs_in_150_mb(
        r##"fn run():
    let line = "Alpha,Beta,Gamma,Delta"
    let seen = {"alpha,beta,gamma,delta": 1}
    let lines = [line]
    let hits = 0
    for i in range(1500000):
        if line.lower() == "x":
            hits += 1
        if line.upper() < "A":
            hits += 1
        if "zz" in line.lower():
            hits += 1
        if line + " " + line in seen:
            hits += 1
        if str(i) in lines:
            hits += 1
    print(hits)

run()
print("done")
"##,
    );
}

#[cfg(target_os = "linux")]
#[test]
fn temporary_dict_keys_are_freed() {
    runs_in_150_mb(
        r##"fn run():
    let line = "Alpha,Beta,Gamma,Delta"
    let d = {"alpha,beta,gamma,delta": 0, "ALPHA,BETA,GAMMA,DELTA": 0}
    let total = 0
    for i in range(1500000):
        total += d[line.lower()]
        d[line.upper()] = 1
        d[line.lower()] += 1
        let one = {str(i % 7): i}
        total += len(one)
    print(total)

run()
print("done")
"##,
    );
}

#[cfg(target_os = "linux")]
#[test]
fn strs_a_number_or_a_method_is_read_from_are_freed() {
    runs_in_150_mb(
        r##"fn run():
    let line = "Alpha,Beta,Gamma,Delta"
    let total = 0
    for i in range(1000000):
        total += len(line.upper())
        total += int(str(i))
        total += int(float(str(i)))
        total += len(line.lower().replace(",", " ").strip())
        total += len(line.upper()[0]) + len(line.lower()[1:3])
        total += len((str(i) + "x") * 2)
        if line.startswith(str(i)):
            total += 1
    print(total)

run()
print("done")
"##,
    );
}

#[cfg(target_os = "linux")]
#[test]
fn strs_made_for_the_file_builtins_are_freed() {
    runs_in_150_mb(
        r##"fn run():
    let line = "Alpha,Beta,Gamma,Delta"
    let total = 0
    for i in range(40000):
        write_file("out" + ".txt", line * 200)
    write_file("big.txt", line * 3000)
    for i in range(4000):
        total += len(read_file("big" + ".txt"))
        let t = read_file("big.txt")
        if file_exists("big.txt" + ""):
            total += len(t)
    print(total)

run()
print("done")
"##,
    );
}

/// A `for` or a comprehension over `split` or over a str frees the strs made
/// for it when nothing keeps the loop's name. Here every name is kept, copied
/// or read after its loop, by one route each.
#[test]
fn a_loop_name_that_is_held_keeps_its_str() {
    prints_after_churn(
        r##"struct Tag:
    label: str

fn store(xs: List<str>, s: str):
    xs.append(s)

fn first(s: str) -> str:
    for w in s.split():
        if w == "b2":
            return w
    return "none"

fn marked(s: str) -> str:
    for w in s.split():
        if w == "b2":
            return w + "!"
    return ""

fn count(s: str) -> int:
    let n = 0
    for w in s.split():
        if w == "b2":
            continue
        if w == "c3":
            break
        n += len(w)
    return n

fn early(s: str) -> int:
    for line in s.split(";"):
        for w in line.split():
            if w == "c3":
                return len(w) + len(line)
    return 0

fn f():
    let text = "a1 " + "b2 " + "c3"
    let held: List<str> = []
    let values: Dict<str, str> = {}
    for a in text.split():
        held.append(a)
    for b in text.split():
        values["k" + b] = b
    for c in text.split():
        let again = c
        held.append(again)
    for d in text.split():
        held.append(str(d))
    for e in text.split():
        held.append(f"{e}")
    for g in text.split():
        held.append(g if len(g) > 1 else "x")
    for h in text.split():
        store(held, h)
    let tag = Tag(label="none")
    let tags: List<Tag> = []
    for t in text.split():
        tag.label = t
    for u in text.split():
        tags.append(Tag(label=u))
    let last = ""
    for i in text.split():
        last = i
    let later = |n: int| "none"
    for j in text.split():
        later = |n: int| j + str(n)
    let copies = [k for k in text.split()]
    let picked = [m if m != "b2" else "z" for m in text.split()]
    let listed = [[n] for n in text.split()]
    let firsts: List<str> = []
    for o in text.split():
        firsts.append(o[0])
    let tail = ""
    for p in text.split():
        tail = p[1:]
    let letters: List<str> = []
    for q in "x" + "yz":
        letters.append(q)
    let sliced = ""
    for r in "pq" + "":
        sliced = r[0:1]
    let word = "before"
    for word in text.split():
        print(len(word))
    for s in text.split():
        for s in s.split("1"):
            print(len(s))
        print(len(s))
    print(churn())
    print(held)
    print(values)
    print(last, later(1), copies, picked, listed)
    print(firsts, tail, letters, sliced, word)
    print(tag.label, tags[0].label, tags[2].label)
    print(first(text), marked(text), count(text), early(text))

f()
"##,
        r##"2
2
2
1
0
0
2
2
2
2
680
["a1", "b2", "c3", "a1", "b2", "c3", "a1", "b2", "c3", "a1", "b2", "c3", "a1", "b2", "c3", "a1", "b2", "c3"]
{"ka1": "a1", "kb2": "b2", "kc3": "c3"}
c3 c31 ["a1", "b2", "c3"] ["a1", "z", "c3"] [["a1"], ["b2"], ["c3"]]
["a", "b", "c"] 3 ["x", "y", "z"] q c3
c3 a1 c3
b2 b2! 2 10"##,
    );
}

/// The strs a loop over `split` or over a str only reads, by each way out of
/// the loop: its end, `break` and `return`.
#[cfg(target_os = "linux")]
#[test]
fn the_strs_of_a_split_or_of_a_strs_characters_are_freed() {
    for source in [
        r##"fn run():
    let line = "Alpha,Beta,Gamma,Delta"
    let total = 0
    for i in range(1500000):
        for w in line.split(","):
            total += len(w)
    print(total)
"##,
        r##"fn run():
    let line = "Alpha,Beta,Gamma,Delta"
    let total = 0
    for i in range(1500000):
        total += len([len(w) for w in line.split(",") if w != "Beta"])
    print(total)
"##,
        r##"fn run():
    let word = "alpha-beta"
    let total = 0
    for i in range(600000):
        for c in word:
            if c == "a":
                total += 1
    print(total)
"##,
        r##"fn run():
    let word = "alpha-beta"
    let total = 0
    for i in range(600000):
        total += len([c.upper() for c in word])
    print(total)
"##,
        r##"fn run():
    let line = "alpha beta gamma delta"
    let counts: Dict<str, int> = {}
    for i in range(1500000):
        for w in line.split():
            if w in counts:
                counts[w] += 1
            else:
                counts[w] = 1
    print(counts)
"##,
        r##"fn has(line: str, what: str) -> int:
    for w in line.split(","):
        if w == what:
            return len(w)
    return 0

fn run():
    let line = "Alpha,Beta,Gamma,Delta"
    let total = 0
    for i in range(1500000):
        total += has(line, "Alpha")
        for w in line.split(","):
            if w == "Alpha":
                break
    print(total)
"##,
        r##"fn run():
    let text = "Alpha Beta\nGamma Delta"
    let total = 0
    for i in range(800000):
        for line in text.split("\n"):
            for w in line.split():
                total += len(w)
    print(total)
"##,
    ] {
        runs_in_150_mb(&format!("{source}\nrun()\nprint(\"done\")\n"));
    }
}
