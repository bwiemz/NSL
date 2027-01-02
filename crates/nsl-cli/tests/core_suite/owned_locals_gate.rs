//! Strings, lists, tuples, dicts, structs and closures that a name owns are
//! freed when the `let` runs again and when the function returns. Each used to
//! stay allocated until the program exited.
//!
//! Freeing one too early is the worse failure, so most of this file is programs
//! that copy or keep a value and then drop the name it came from. They run with
//! `MALLOC_PERTURB_`, under which freed memory is overwritten at once.
//!
//! The memory tests run a built program under an address-space limit that it
//! can only meet when the values are freed.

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
        "{:?}\n{stdout}\n{}",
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

#[test]
fn a_copy_of_a_value_outlives_the_name() {
    // alias then reassign
    prints(
        r##"let a = [1, 2]
let b = a
a = [3]
let s = "x" + str(1)
let t = s
s = "y" + str(2)
print(b)
print(a)
print(t)
print(s)
"##,
        r##"[1, 2]
[3]
x1
y2"##,
    );
    // str passthrough
    prints(
        r##"let a = "a" + str(1)
let b = str(a)
let c = f"{a}"
let e = (a)
a = "a" + str(2)
let junk = "zz" + str(3)
print(a)
print(b)
print(c)
print(e)
"##,
        r##"a2
a1
a1
a1"##,
    );
    // conditional alias
    prints(
        r##"let s = "s" + str(1)
let pick = s if len(s) > 1 else "none"
s = "s" + str(2)
let junk = "z" + str(3)
print(pick)
print(s)
"##,
        r##"s1
s2"##,
    );
    // nested lists
    prints(
        r##"let m = [[1, 2], [3, 4]]
let row = m[0]
let tail = m[1:]
m = [[9, 9]]
let junk = [[0]]
print(row)
print(tail)
print(m)
"##,
        r##"[1, 2]
[[3, 4]]
[[9, 9]]"##,
    );
    // destructure
    prints(
        r##"let pair = (1, "x" + str(2))
let (n, label) = pair
pair = (3, "y")
let junk = [0, 0]
print(n)
print(label)
print(pair)
"##,
        r##"1
x2
(3, "y")"##,
    );
    // split element escapes
    prints(
        r##"let kept: List<str> = []
for i in 0..4:
    let parts = ("a,b" + str(i)).split(",")
    kept.append(parts[1])
    let again = parts
    print(again)
print(kept)
"##,
        r##"["a", "b0"]
["a", "b1"]
["a", "b2"]
["a", "b3"]
["b0", "b1", "b2", "b3"]"##,
    );
}

#[test]
fn what_a_container_or_a_function_keeps_stays_alive() {
    // stored in containers
    prints(
        r##"struct P:
    name: str
    tags: List<str>
let keep: List<str> = []
let lists: List<List<int>> = []
let ps: List<P> = []
for i in 0..6:
    let s = "s" + str(i)
    let xs = [i, i]
    let tags = ["t" + str(i)]
    keep.append(s)
    lists.append(xs)
    ps.append(P(name=s, tags=tags))
    let pair = (s, xs)
    let d = {"k": xs}
    let back = d["k"]
    print(back)
print(keep)
print(lists)
for p in ps:
    print(p.name)
    print(p.tags)
"##,
        r##"[0, 0]
[1, 1]
[2, 2]
[3, 3]
[4, 4]
[5, 5]
["s0", "s1", "s2", "s3", "s4", "s5"]
[[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5]]
s0
["t0"]
s1
["t1"]
s2
["t2"]
s3
["t3"]
s4
["t4"]
s5
["t5"]"##,
    );
    // stored by assignment
    prints(
        r##"struct P:
    name: str
let p = P(name="start")
let xs = ["a", "b"]
let d = {"x": "y"}
for i in 0..4:
    let s = "n" + str(i)
    let t = "m" + str(i)
    let u = "u" + str(i)
    p.name = s
    xs[0] = t
    d["x"] = u
    let junk = "zz" + str(i * 1000)
    print(p.name)
    print(xs)
    print(d["x"])
"##,
        r##"n0
["m0", "b"]
u0
n1
["m1", "b"]
u1
n2
["m2", "b"]
u2
n3
["m3", "b"]
u3"##,
    );
    // user fn keeps
    prints(
        r##"fn box(xs: List<int>) -> List<List<int>>:
    return [xs]
let held: List<List<int>> = []
for i in 0..5:
    let xs = [i, i * i]
    let b = box(xs)
    held.append(b[0])
print(held)
"##,
        r##"[[0, 0], [1, 1], [2, 4], [3, 9], [4, 16]]"##,
    );
    // returns
    prints(
        r##"struct P:
    name: str
    size: int
fn mk_list(i: int) -> List<int>:
    let xs = [i, i + 1]
    return xs
fn mk_str(i: int) -> str:
    let s = "v" + str(i)
    return s
fn mk_struct(i: int) -> P:
    let n = "p" + str(i)
    let p = P(name=n, size=i)
    return p
fn mk_wrapped(i: int) -> List<str>:
    let s = "w" + str(i)
    return [s, s]
fn passthrough(s: str) -> str:
    return s
let a = mk_list(1)
let b = mk_str(2)
let p = mk_struct(3)
let w = mk_wrapped(4)
let q = "q" + str(5)
let r = passthrough(q)
q = "q" + str(6)
let junk = mk_list(100)
let junk2 = mk_str(100)
print(a)
print(b)
print(p.name)
print(p.size)
print(w)
print(r)
print(q)
"##,
        r##"[1, 2]
v2
p3
3
["w4", "w4"]
q5
q6"##,
    );
    // shadowed builtin
    prints(
        r##"fn len(xs: List<int>) -> List<int>:
    return xs
let a = [7, 8]
let b = len(a)
a = [9]
let junk = [0, 0]
print(b)
print(a)
"##,
        r##"[7, 8]
[9]"##,
    );
}

#[test]
fn rebinding_and_shadowing() {
    // accumulate string
    prints(
        r##"let s = ""
for i in 0..50:
    s = s + str(i % 10)
    if i % 7 == 0:
        s = "r" + s
s = "lit"
s = s + "a"
s = s + s
print(s)
let msg = "start"
for i in 0..5:
    msg = f"{msg}-{i}"
print(msg)
"##,
        r##"litalita
start-0-1-2-3-4"##,
    );
    // self referential let
    prints(
        r##"let s = "a" + str(0)
for i in 0..4:
    let s = s + "b"
    print(s)
print(s)
let xs = [1]
for i in 0..3:
    let xs = [xs[0] + i]
    print(xs)
print(xs)
"##,
        r##"a0b
a0bb
a0bbb
a0bbbb
a0bbbb
[1]
[2]
[4]
[4]"##,
    );
    // shadow in blocks
    prints(
        r##"let xs = [1, 1]
let s = "o" + str(1)
if len(xs) > 0:
    let xs = [2, 2]
    let s = "i" + str(2)
    print(xs)
    print(s)
for i in 0..3:
    let xs = [i]
    let s = f"inner {i}"
    print(xs)
    print(s)
print(xs)
print(s)
"##,
        r##"[2, 2]
i2
[0]
inner 0
[1]
inner 1
[2]
inner 2
[2]
inner 2"##,
    );
    // iterate and mutate
    prints(
        r##"let xs = [1, 2, 3]
for x in xs:
    xs = [x * 10]
    print(x)
print(xs)
let ys = [1, 2]
for y in ys:
    let ys = [y]
    print(ys)
print(ys)
let zs = [4, 5]
let doubled = [z * 2 for z in zs]
for z in zs:
    if z < 6:
        zs.append(z + 2)
print(zs)
print(doubled)
"##,
        r##"1
2
3
[30]
[1]
[2]
[2]
[4, 5, 6, 7]
[8, 10]"##,
    );
    // plus equals
    prints(
        r##"let s = "a" + str(0)
for i in 0..4:
    s += "b"
    print(s)
"##,
        r##"a0b
a0bb
a0bbb
a0bbbb"##,
    );
    // block expr and if stmt
    prints(
        r##"let s = "base" + str(0)
for i in 0..6:
    if i % 2 == 0:
        s = "even" + str(i)
    elif i == 3:
        s = "three"
    else:
        s = s + "!"
    print(s)
print(s)
"##,
        r##"even0
even0!
even2
three
even4
even4!
even4!"##,
    );
}

#[test]
fn early_returns_and_captures() {
    // early exits
    prints(
        r##"fn f(n: int) -> int:
    let total = 0
    for i in 0..n:
        let s = "i" + str(i)
        let xs = [i]
        if i == 2:
            continue
        if i == 5:
            return total + len(s) + xs[0]
        if i == 8:
            break
        total = total + len(s) + len(xs)
    let tail = "t" + str(total)
    return len(tail)
print(f(4))
print(f(20))
print(f(0))
fn g(n: int):
    let s = "g" + str(n)
    if n > 0:
        g(n - 1)
    print(s)
    return
g(4)
"##,
        r##"2
19
2
g0
g1
g2
g3
g4"##,
    );
    // capture owned
    prints(
        r##"let words = ["a" + str(1), "b"]
let prefix = "p" + str(2)
let f = |i: int| prefix + str(i)
let g = |i: int| len(words) + i
for i in 0..3:
    let prefix = "q" + str(i)
    let words = [prefix]
    print(f(i))
    print(g(i))
    print(words)
"##,
        r##"p20
2
["q0"]
p21
3
["q1"]
p22
4
["q2"]"##,
    );
    // closures2
    prints(
        r##"fn make_adder(k: int) -> int:
    let offset = k * 2
    let f = |v: int| v + offset
    return f(1) + f(2)
let total = 0
for i in 0..10:
    let f = |v: int| v + i
    total = total + f(1) + make_adder(i)
print(total)
let base = 5
let keep = |v: int| v * base
for i in 0..3:
    let keep = |v: int| v - base
    print(keep(i))
print(keep(2))
"##,
        r##"265
-5
-4
-3
-3"##,
    );
    // lambda param same name
    prints(
        r##"let xs = [1, 2]
let f = |xs: int| xs + 1
let ys = [xs[0], f(2)]
print(ys)
print(xs)
"##,
        r##"[1, 3]
[1, 2]"##,
    );
    // const like
    prints(
        r##"const PREFIX = "prefix"
const NUM = 3
fn f() -> int:
    let a = PREFIX
    let b = PREFIX + "x"
    let c = "a" + "b"
    let d = "ab" * NUM
    let e = f"{NUM}-{NUM}"
    let g = str(NUM)
    print(a)
    print(b)
    print(c)
    print(d)
    print(e)
    print(g)
    return len(a) + len(b)
for i in 0..4:
    let p = PREFIX
    let q = "lit" + "eral"
    let r = 2 * "cd"
    let empty = ""
    let z = empty + ""
    let e2: List<int> = []
    print(p + q + r + z)
    print(e2)
    print(f())
print(PREFIX)
"##,
        r##"prefixliteralcdcd
[]
prefix
prefixx
ab
ababab
3-3
3
13
prefixliteralcdcd
[]
prefix
prefixx
ab
ababab
3-3
3
13
prefixliteralcdcd
[]
prefix
prefixx
ab
ababab
3-3
3
13
prefixliteralcdcd
[]
prefix
prefixx
ab
ababab
3-3
3
13
prefix"##,
    );
}

#[test]
fn methods_builtins_and_model_methods() {
    // model method
    prints(
        r##"model M:
    w: Tensor = ones([2, 2])

    fn run(self, x: Tensor) -> Tensor:
        let sh = x.shape
        let tag = "n" + str(sh[0])
        let dims = [sh[0], sh[1]]
        if len(tag) > 0:
            return x @ self.w
        return x

    fn names(self, n: int) -> str:
        let parts = ["x", "y" + str(n)]
        let joined = "-".join(parts)
        return joined

let m = M()
let names: List<str> = []
for i in 0..5:
    let y = m.run(ones([2, 2]))
    names.append(m.names(i))
    print(sum(y).item())
print(names)
"##,
        r##"8
8
8
8
8
["x-y0", "x-y1", "x-y2", "x-y3", "x-y4"]"##,
    );
    // string ops
    prints(
        r##"let out: List<str> = []
for i in 0..5:
    let s = " Ab" + str(i) + " "
    let u = s.upper()
    let l = s.lower()
    let t = s.strip()
    let r = s.replace("A", "Z")
    let parts = s.split(" ")
    let sl = s[1:3]
    let ch = s[1]
    let j = "+".join(parts)
    print(u + l + t + r + sl + ch + j)
    print(parts)
    out.append(t)
    out.append(sl + "!")
print(out)
"##,
        r##" AB0  ab0 Ab0 Zb0 AbA+Ab0+
["", "Ab0", ""]
 AB1  ab1 Ab1 Zb1 AbA+Ab1+
["", "Ab1", ""]
 AB2  ab2 Ab2 Zb2 AbA+Ab2+
["", "Ab2", ""]
 AB3  ab3 Ab3 Zb3 AbA+Ab3+
["", "Ab3", ""]
 AB4  ab4 Ab4 Zb4 AbA+Ab4+
["", "Ab4", ""]
["Ab0", "Ab!", "Ab1", "Ab!", "Ab2", "Ab!", "Ab3", "Ab!", "Ab4", "Ab!"]"##,
    );
    // shape lists
    prints(
        r##"let total = 0
for i in 1..6:
    let x = zeros([i, i + 1])
    let sh = x.shape
    total = total + sh[0] * sh[1]
    let z = zeros(sh)
    print(sh)
    print(z.shape)
print(total)
"##,
        r##"[1, 2]
[1, 2]
[2, 3]
[2, 3]
[3, 4]
[3, 4]
[4, 5]
[4, 5]
[5, 6]
[5, 6]
70"##,
    );
    // dict keys reused
    prints(
        r##"let d = {"a": 1}
let total = 0
for i in 0..20:
    let k = "key" + str(i)
    d[k] = i
    if k in d:
        total = total + d[k]
let k2 = "key" + str(7)
print(d[k2])
print(len(d))
print(total)
"##,
        r##"7
21
190"##,
    );
}

/// A 1 KB string made 300000 times over, by a `let` and by an assignment.
#[test]
#[cfg(target_os = "linux")]
fn strings_bound_to_names_are_freed() {
    runs_in_150_mb(
        r##"let pad = "x" * 1000
let acc = ""
let total = 0
for i in 0..300000:
    let s = pad + str(i)
    let t = pad[1:]
    let u = pad.upper()
    acc = f"{i}:{pad}"
    total = total + len(s) + len(t) + len(u) + len(acc)
print("done")
"##,
    );
}

/// 8 KB lists, in a loop and in a function that returns early.
#[test]
#[cfg(target_os = "linux")]
fn lists_and_tuples_bound_to_names_are_freed() {
    runs_in_150_mb(
        r##"fn f(i: int) -> int:
    let xs = [j for j in 0..1000]
    if i % 2 == 0:
        return len(xs)
    let ys = xs[1:]
    return len(ys)
let total = 0
for i in 0..40000:
    total = total + f(i)
    let a = [j for j in 0..1000]
    let b = a[:999]
    let c: List<int> = []
    c.append(i)
    let pair = (i, i)
    total = total + a[0] + len(b) + len(c) + pair[0]
print("done")
"##,
    );
}

/// A dict with a 1 KB key.
#[test]
#[cfg(target_os = "linux")]
fn dicts_bound_to_names_are_freed() {
    runs_in_150_mb(
        r##"let key = "k" * 1000
let total = 0
for i in 0..300000:
    let d = {"a": i}
    d[key] = i
    total = total + d[key] + d["a"]
print("done")
"##,
    );
}

/// An 800-byte struct.
#[test]
#[cfg(target_os = "linux")]
fn structs_bound_to_names_are_freed() {
    runs_in_150_mb(
        r##"struct Wide:
    f0: int
    f1: int
    f2: int
    f3: int
    f4: int
    f5: int
    f6: int
    f7: int
    f8: int
    f9: int
    f10: int
    f11: int
    f12: int
    f13: int
    f14: int
    f15: int
    f16: int
    f17: int
    f18: int
    f19: int
    f20: int
    f21: int
    f22: int
    f23: int
    f24: int
    f25: int
    f26: int
    f27: int
    f28: int
    f29: int
    f30: int
    f31: int
    f32: int
    f33: int
    f34: int
    f35: int
    f36: int
    f37: int
    f38: int
    f39: int
    f40: int
    f41: int
    f42: int
    f43: int
    f44: int
    f45: int
    f46: int
    f47: int
    f48: int
    f49: int
    f50: int
    f51: int
    f52: int
    f53: int
    f54: int
    f55: int
    f56: int
    f57: int
    f58: int
    f59: int
    f60: int
    f61: int
    f62: int
    f63: int
    f64: int
    f65: int
    f66: int
    f67: int
    f68: int
    f69: int
    f70: int
    f71: int
    f72: int
    f73: int
    f74: int
    f75: int
    f76: int
    f77: int
    f78: int
    f79: int
    f80: int
    f81: int
    f82: int
    f83: int
    f84: int
    f85: int
    f86: int
    f87: int
    f88: int
    f89: int
    f90: int
    f91: int
    f92: int
    f93: int
    f94: int
    f95: int
    f96: int
    f97: int
    f98: int
    f99: int
let total = 0
for i in 0..400000:
    let w = Wide(f0=i, f1=i, f2=i, f3=i, f4=i, f5=i, f6=i, f7=i, f8=i, f9=i, f10=i, f11=i, f12=i, f13=i, f14=i, f15=i, f16=i, f17=i, f18=i, f19=i, f20=i, f21=i, f22=i, f23=i, f24=i, f25=i, f26=i, f27=i, f28=i, f29=i, f30=i, f31=i, f32=i, f33=i, f34=i, f35=i, f36=i, f37=i, f38=i, f39=i, f40=i, f41=i, f42=i, f43=i, f44=i, f45=i, f46=i, f47=i, f48=i, f49=i, f50=i, f51=i, f52=i, f53=i, f54=i, f55=i, f56=i, f57=i, f58=i, f59=i, f60=i, f61=i, f62=i, f63=i, f64=i, f65=i, f66=i, f67=i, f68=i, f69=i, f70=i, f71=i, f72=i, f73=i, f74=i, f75=i, f76=i, f77=i, f78=i, f79=i, f80=i, f81=i, f82=i, f83=i, f84=i, f85=i, f86=i, f87=i, f88=i, f89=i, f90=i, f91=i, f92=i, f93=i, f94=i, f95=i, f96=i, f97=i, f98=i, f99=i)
    total = total + w.f0 + w.f99
print("done")
"##,
    );
}

/// A closure over 60 values, about 500 bytes.
#[test]
#[cfg(target_os = "linux")]
fn closures_bound_to_names_are_freed() {
    runs_in_150_mb(
        r##"let c0 = 0
let c1 = 1
let c2 = 2
let c3 = 3
let c4 = 4
let c5 = 5
let c6 = 6
let c7 = 7
let c8 = 8
let c9 = 9
let c10 = 10
let c11 = 11
let c12 = 12
let c13 = 13
let c14 = 14
let c15 = 15
let c16 = 16
let c17 = 17
let c18 = 18
let c19 = 19
let c20 = 20
let c21 = 21
let c22 = 22
let c23 = 23
let c24 = 24
let c25 = 25
let c26 = 26
let c27 = 27
let c28 = 28
let c29 = 29
let c30 = 30
let c31 = 31
let c32 = 32
let c33 = 33
let c34 = 34
let c35 = 35
let c36 = 36
let c37 = 37
let c38 = 38
let c39 = 39
let c40 = 40
let c41 = 41
let c42 = 42
let c43 = 43
let c44 = 44
let c45 = 45
let c46 = 46
let c47 = 47
let c48 = 48
let c49 = 49
let c50 = 50
let c51 = 51
let c52 = 52
let c53 = 53
let c54 = 54
let c55 = 55
let c56 = 56
let c57 = 57
let c58 = 58
let c59 = 59
let total = 0
for i in 0..500000:
    let f = |v: int| v + c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8 + c9 + c10 + c11 + c12 + c13 + c14 + c15 + c16 + c17 + c18 + c19 + c20 + c21 + c22 + c23 + c24 + c25 + c26 + c27 + c28 + c29 + c30 + c31 + c32 + c33 + c34 + c35 + c36 + c37 + c38 + c39 + c40 + c41 + c42 + c43 + c44 + c45 + c46 + c47 + c48 + c49 + c50 + c51 + c52 + c53 + c54 + c55 + c56 + c57 + c58 + c59
    total = total + f(i)
print("done")
"##,
    );
}

/// `x.shape` of a 1000-dimensional tensor is an 8 KB list.
#[test]
#[cfg(target_os = "linux")]
fn shape_lists_bound_in_a_model_method_are_freed() {
    runs_in_150_mb(
        r##"model M:
    w: Tensor = ones([1])

    fn rank(self, x: Tensor) -> int:
        let sh = x.shape
        return len(sh)

let m = M()
let x = ones([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
let total = 0
for i in 0..40000:
    total = total + m.rank(x)
print("done")
"##,
    );
}

/// A shape list a name owns is still freed after it was passed to `reshape` or
/// `expand`, which copy the dimensions out of it. The stdlib `Attention` does
/// this on every call.
#[cfg(target_os = "linux")]
#[test]
fn shape_lists_passed_to_reshape_and_expand_are_freed() {
    let dims = vec!["1"; 1000].join(", ");
    runs_in_150_mb(&format!(
        r##"model M:
    w: Tensor = ones([1])

    fn rank(self, x: Tensor) -> int:
        let reshaped = x.shape
        let expanded = x.shape
        let y = x.reshape(reshaped)
        let z = y.expand(expanded)
        return z.ndim

let m = M()
let x = ones([{dims}])
let total = 0
for i in range(20000):
    total = total + m.rank(x)
assert(total == 20000000)
print("done")
"##
    ));
}

#[test]
fn a_shape_list_passed_to_reshape_and_expand_is_still_readable() {
    prints(
        r##"model M:
    w: Tensor = ones([1])

    fn keep(self, x: Tensor) -> List<int>:
        let sh = [2, 3]
        let y = x.reshape(sh)
        let z = y.expand(sh)
        print(z.shape)
        print(sh)
        return sh

let m = M()
let s = m.keep(ones([6]))
print(s)
"##,
        r##"[2, 3]
[2, 3]
[2, 3]"##,
    );
}
