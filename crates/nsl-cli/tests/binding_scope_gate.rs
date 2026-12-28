//! What a name means after it was bound in parentheses, by a `match` arm, by a
//! comprehension or by a loop. Each program here used to read a freed tensor,
//! lose the value of an outer variable or fail to compile.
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
        // Freed memory is overwritten, so a stale read does not pass by luck.
        .env("MALLOC_PERTURB_", "165")
        .output()
        .unwrap()
}

/// The lines a program prints, which must end by exiting normally.
fn lines_of(source: &str) -> Vec<String> {
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), source, &["run"]);
    assert!(out.status.success(), "{:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap().lines().map(String::from).collect()
}

/// Build `source` and run it with 150 MB of address space. One thread and one
/// allocator arena keep the baseline far below that on any machine.
#[cfg(target_os = "linux")]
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

const FOURS: &str = "tensor([1.0, 1.0, 1.0, 1.0])";
const TWOS: &str = "tensor([2.0, 2.0, 2.0, 2.0])";

/// `let q = (p)` took the parameter, the field or the list element for its own
/// and freed it on return.
#[test]
fn a_parenthesised_read_borrows_as_the_plain_one_does() {
    let out = lines_of(
        r#"model M:
    w: Tensor = ones([4])

fn through_param(p: Tensor) -> float:
    let q = (p)
    return sum(q).item()

fn through_field(m: M) -> float:
    let r = ((m).w)
    return sum(r).item()

fn through_element(l: List<Tensor>) -> float:
    let r = (l[0])
    return sum(r).item()

fn assigned(p) -> int:
    let q = ones([4])
    q = (p)
    print(q)
    return 0

let a = ones([4])
let m = M()
let l = [ones([4]) * 2.0]
for i in range(2):
    print(through_param(a))
    print(through_field(m))
    print(through_element(l))
assigned(a)
print(a)
print(m.w)
print(l[0])
"#,
    );
    assert_eq!(out, ["4", "4", "8", "4", "4", "8", FOURS, FOURS, FOURS, TWOS]);
}

/// The assignment forms took a reference and released it before the change, and
/// still do: 4 MB tensors over 200 calls of each.
#[test]
#[cfg(target_os = "linux")]
fn a_parenthesised_assignment_still_releases_its_reference() {
    runs_in_150_mb(
        r#"fn from_param(p: Tensor) -> float:
    let q = ones([1000000])
    q = (p)
    return sum(q).item()

fn from_element(l: List<Tensor>) -> float:
    let q = ones([1000000])
    q = (l[0])
    return sum(q).item()

let t = 0.0
for i in range(200):
    let a = ones([1000000])
    t += from_param(a)
    t += from_element([a])
print("done")
"#,
    );
}

/// `match ones([4]) * 2.0: case x:` bound `x` to the statement's own temporary,
/// so a field store, a loop and a comprehension over `x` took the match's
/// reference for theirs and the tensor was freed under them.
#[test]
fn an_arm_name_keeps_a_temporary_subject_alive_where_it_is_stored() {
    let out = lines_of(
        r#"struct S:
    t: Tensor

model M:
    w: Tensor = ones([4])

let m = M()
let s = S(t = ones([4]))
let listed: List<Tensor> = []
let named: Dict<str, Tensor> = {}

fn give() -> Tensor:
    match ones([4]) * 2.0:
        case v:
            return v
    return ones([4])

match ones([4]) * 2.0:
    case x:
        m.w = x
match ones([4]) * 2.0:
    case x:
        s.t = x
match ones([4]) * 2.0:
    case x:
        match x:
            case y:
                listed = [y]
match ones([4]) * 2.0:
    case x:
        named = {"k": x}
let given = give()
let later = ones([4]) * 7.0
print(m.w)
print(s.t)
print(listed[0])
print(named["k"])
print(given)

match ones([2, 2]) * 2.0:
    case t:
        for row in t:
            print(row)
        let z = ones([2, 2]) * 7.0
        print(t)
        let rows = [r * 1.0 for r in t]
        let z2 = ones([2, 2]) * 8.0
        print(t)
        print(rows)
"#,
    );
    let pair = "tensor([2.0, 2.0])";
    let square = "tensor([[2.0, 2.0], [2.0, 2.0]])";
    let rows = format!("[{pair}, {pair}]");
    assert_eq!(out, [TWOS, TWOS, TWOS, TWOS, TWOS, pair, pair, square, square, rows.as_str()]);
}

/// Where the value's type is not known, nothing takes a reference where it goes,
/// so the match must not free a temporary the arm may keep.
#[test]
fn an_arm_of_unknown_type_does_not_free_what_it_keeps() {
    let out = lines_of(
        r#"fn append(l: List<Tensor>, p):
    l.append(p)

fn show(t: Tensor):
    print(t)

fn assigned(x) -> int:
    let a = x.clone()
    match x * 2.0:
        case v:
            a = v
    let later = ones([4]) * 7.0
    show(a)
    return 0

fn renamed(x) -> int:
    match x * 2.0:
        case v:
            match v:
                case w:
                    let b = w
                    let c = b
                    let later = ones([4]) * 7.0
                    show(c)
    return 0

fn appended(x) -> int:
    let l: List<Tensor> = []
    match x * 2.0:
        case v:
            l.append(v)
    match x * 3.0:
        case v:
            append(l, v)
    let later = ones([4]) * 7.0
    print(l)
    return 0

fn branched(x, side: int) -> int:
    let a = x.clone()
    match x * 2.0:
        case v:
            a = if side > 0:
                v
            else:
                v
    let later = ones([4]) * 7.0
    show(a)
    return 0

fn renamed_lent(x) -> int:
    let s = x.clone()
    match s:
        case v:
            let b = v
            show(b)
    let later = ones([4]) * 7.0
    show(s)
    return 0

fn lent(p) -> int:
    match p:
        case v:
            let b = v
            show(b)
    return 0

let ones_ = ones([4])
assigned(ones_)
renamed(ones_)
appended(ones_)
branched(ones_, 1)
branched(ones_, 0)
renamed_lent(ones_)
lent(ones_)
lent(ones_)
print(ones_)
"#,
    );
    let threes = "tensor([3.0, 3.0, 3.0, 3.0])";
    let both = format!("[{TWOS}, {threes}]");
    assert_eq!(out, [TWOS, TWOS, both.as_str(), TWOS, TWOS, FOURS, FOURS, FOURS, FOURS, FOURS]);
}

/// Storing into a field, looping, reading and passing to a function or method
/// that declares a tensor leave nothing behind: 4 MB tensors over 200 turns of
/// each.
#[test]
#[cfg(target_os = "linux")]
fn a_temporary_subject_is_still_freed_after_its_arms() {
    runs_in_150_mb(
        r#"model M:
    w: Tensor = ones([1000000])

    fn forward(self, x: Tensor) -> float:
        return sum(x * self.w).item()

let m = M()

fn score(t: Tensor) -> float:
    return sum(t).item()

fn passes(x, m: M) -> float:
    let total = 0.0
    match x * 2.0:
        case v:
            total = score(v) + m.forward((v))
    return total

fn reads(x: Tensor) -> int:
    let total = 0.0
    match x * 2.0:
        case v:
            total += sum(v * 2.0).item()
            total += v.sum().item()
            for row in v:
                total += 1.0
                break
            print(v.shape)
    return 0

let base = ones([1000000])
for i in range(200):
    match ones([1000000]) * 2.0:
        case x:
            m.w = x
    match ones([2, 500000]) * 2.0:
        case x:
            let t = 0.0
            for row in x:
                t += sum(row).item()
    reads(base)
    passes(base, m)
print("done")
"#,
    );
}

/// What a loop's iterable computes on the way (`x * 2.0` of `x * 2.0 + 1.0`)
/// stayed listed after the loop, so a statement outside the `if`, arm or outer
/// loop around it freed a value that did not reach it: a verifier error.
#[test]
fn a_loop_inside_a_branch_or_a_loop_compiles() {
    let out = lines_of(
        r#"model B:
    w: Tensor = ones([2])

model M:
    blocks: [B; 2] = B()

fn make(t: Tensor) -> M:
    print(t)
    return M()

fn branches(x: Tensor, flag: int) -> int:
    if flag > 0:
        for t in [x * 2.0 + 1.0]:
            print(t)
    if flag > 0:
        for row in x.reshape([1, 2]) * 2.0 + 1.0:
            print(row)
    if flag > 0:
        for i in range(int(sum(x * 2.0).item()) - 3):
            print(i)
    if flag > 0:
        for b in make(x * 3.0 + 1.0).blocks:
            print(b.w)
    match flag:
        case 1:
            for t in [x * 2.0 + 1.0]:
                return 7
        case _:
            print(0)
    return 3

fn jumps(x: Tensor):
    for i in range(3):
        for t in [x * 2.0 + 1.0]:
            print(t)
        if i == 0:
            continue
        print(i)
        break
    for i in range(2):
        for t in [x * 2.0 + 1.0]:
            print(t)
        break
    print(x)

let x = ones([2])
print(branches(x, 0))
print(branches(x, 1))
jumps(x)
"#,
    );
    let three = "tensor([3.0, 3.0])";
    let one = "tensor([1.0, 1.0])";
    let four = "tensor([4.0, 4.0])";
    assert_eq!(
        out,
        [
            "0", "3", // flag 0
            three, three, "0", four, one, one, "7", // flag 1
            three, three, "1", three, one, // jumps
        ]
    );
}

/// The same loops give back what they computed: 4 MB tensors over 200 turns.
#[test]
#[cfg(target_os = "linux")]
fn a_loop_iterable_is_freed_when_the_loop_ends() {
    runs_in_150_mb(
        r#"fn rows(x: Tensor) -> float:
    let total = 0.0
    if total < 1.0:
        for row in x * 2.0 + 1.0:
            total += sum(row).item()
    return total

let x = ones([2, 500000])
let t = 0.0
for i in range(200):
    t += rows(x)
print("done")
"#,
    );
}

/// A comprehension's variable replaced an outer variable of the same name, so
/// the outer one read a freed row, the wrong value or did not compile.
#[test]
fn a_comprehension_variable_is_its_own() {
    let out = lines_of(
        r#"fn inside() -> int:
    let t = ones([4]) * 5.0
    let l = [sum(t).item() for t in ones([2, 3])]
    print(t)
    return 0

let t = ones([4])
let rows = [sum(t).item() for t in ones([2, 3])]
print(rows)
print(t)
let n = 100
print([n * 2 for n in [1, 2]])
print(n)
print([n for n in ["a", "b"]])
print(n + 1)
let x = [1, 2, 3]
print([x for x in x])
print(x)
let y = ones([4])
print([y * 2.0 for y in [1.5, 2.5]])
print(y)
let a = 7
let b = "s"
let pairs = [(1, ones([2]))]
print([a + int(sum(b).item()) for (a, b) in pairs])
print(a)
print(b)
let nest = [[1, 2], [3]]
print([[v * 10 for v in v] for v in nest])
for i in range(2):
    print([t for t in [i, i]])
    print(t)
inside()
"#,
    );
    let fives = "tensor([5.0, 5.0, 5.0, 5.0])";
    assert_eq!(
        out,
        [
            "[3, 3]", FOURS, "[2, 4]", "100", "[\"a\", \"b\"]", "101", "[1, 2, 3]", "[1, 2, 3]",
            "[3, 5]", FOURS, "[3]", "7", "s", "[[10, 20], [30]]", "[0, 0]", FOURS, "[1, 1]",
            FOURS, fives,
        ]
    );
}

/// A `for` or `while let` that bound nothing left its name reading zero, a
/// null tensor or a null list, whatever the name held before.
#[test]
fn a_loop_that_binds_nothing_leaves_the_name_as_it_was() {
    let out = lines_of(
        r#"fn from_param(m: Tensor, l: List<Tensor>) -> Tensor:
    for m in l:
        print(m)
    return m

let m = ones([4])
let empty: List<Tensor> = []
for m in empty:
    print(m)
print(m)
let x = 100
for x in range(0):
    print(x)
print(x)
let s = "hi"
let no_strs: List<str> = []
for s in no_strs:
    print(s)
print(s)
let v = [1, 2]
let no_lists: List<List<int>> = []
for v in no_lists:
    print(v)
print(v)
let f = 2.5
let no_floats: List<float> = []
for f in no_floats:
    print(f)
print(f)
let a = 1
let b = ones([4]) * 2.0
let no_pairs: List<(int, Tensor)> = []
for (a, b) in no_pairs:
    print(a)
print(a)
print(b)
let n = 5
while let n = 0:
    print(n)
print(n)
let t = ones([4])
while let t = 0:
    print(t)
print(t)
print(from_param(ones([4]) * 2.0, empty))
for x in [1, 2]:
    let y = x
print(x)
for x in range(9):
    if x == 3:
        break
print(x)
let c = 3
while let c = c - 1:
    print(c)
print(c)
for q in range(3):
    let y = q
let q = 42
for q in range(0):
    print(q)
print(q)
"#,
    );
    assert_eq!(
        out,
        [
            FOURS, "100", "hi", "[1, 2]", "2.5", "1", TWOS, "5", FOURS, TWOS, "2", "3", "2", "1",
            "1", "42",
        ]
    );
}

/// The empty loop runs on the first turn only, and a rebinding compiled before
/// it releases the tensor the name held then.
#[test]
fn a_name_kept_by_an_empty_loop_holds_its_tensor() {
    let out = lines_of(
        r#"fn f(l: List<Tensor>) -> int:
    let m = ones([4])
    for i in range(3):
        if i == 1:
            m = ones([4]) * 2.0
        if i == 0:
            for m in l:
                print(m)
        let z = ones([4]) * 7.0
        print(m)
    return 0

f([])
"#,
    );
    assert_eq!(out.len(), 3, "{out:?}");
    assert_eq!(out[0], FOURS);
}

/// A list written around a named tensor took no reference of its own, so the
/// loop's name, read after the loop, read a tensor freed when the name it came
/// from was bound again, zipped, chained, returned or captured.
#[test]
fn a_loop_name_outlives_the_name_its_list_was_written_around() {
    let out = lines_of(
        r#"model M:
    w: Tensor = ones([4]) * 3.0

    fn forward(self) -> Tensor:
        let a = self.w * 2.0
        let b = ones([4])
        for b in [a, self.w]:
            pass
        a = self.w * 3.0
        self.w = ones([4]) * 5.0
        let z = ones([4]) * 7.0
        return b

fn wrap(p: Tensor) -> List<Tensor>:
    return [p]

fn returned(t: Tensor) -> Tensor:
    let a = ones([4]) * 2.0
    let b = ones([4])
    for b in [a]:
        pass
    a = t * 3.0
    return b

fn captured() -> int:
    let a = ones([4]) * 2.0
    let b = ones([4])
    for b in [a]:
        pass
    a = ones([4]) * 3.0
    let z = ones([4]) * 7.0
    let times = |x: float| b * x
    print(times(1.0))
    return 0

let a = ones([4])
let b = ones([4])
for b in [a * 2.0, a]:
    pass
a = ones([4]) * 9.0
let z1 = ones([4]) * 7.0
print(b)

let c = ones([4]) * 2.0
let listed = [c]
let d = ones([4])
for d in listed:
    pass
c = ones([4]) * 9.0
let z2 = ones([4]) * 7.0
print(d)

let e = ones([4])
for i in range(3):
    let f = ones([4]) * 2.0
    for e in [f]:
        pass
let z3 = ones([4]) * 7.0
print(e)

let g = ones([4])
let h = ones([4])
let k = ones([4])
for h in [g]:
    pass
for k in [h]:
    pass
g = ones([4]) * 9.0
let z4 = ones([4]) * 7.0
print(k)

let m = ones([4]) * 3.0
let n = ones([4])
for (i, n) in enumerate([m]):
    pass
m = ones([4]) * 9.0
let z5 = ones([4]) * 7.0
print(n)
for (n, j) in zip([m], [1]):
    pass
m = ones([4])
let z6 = ones([4]) * 7.0
print(n)

let wrapped = ones([4]) * 2.0
let o = ones([4])
for o in wrap(wrapped):
    pass
wrapped = ones([4]) * 9.0
let z7 = ones([4]) * 7.0
print(o)

let rows = ones([2, 4]) * 2.0
let p = ones([4])
for row in rows:
    for p in [row]:
        pass
let z8 = ones([4]) * 7.0
print(p)

print(returned(ones([4])))
captured()
print(M().forward())
"#,
    );
    let threes = "tensor([3.0, 3.0, 3.0, 3.0])";
    let nines = "tensor([9.0, 9.0, 9.0, 9.0])";
    assert_eq!(
        out,
        [FOURS, TWOS, TWOS, FOURS, threes, nines, TWOS, TWOS, TWOS, TWOS, threes]
    );
}

/// A loop that bound nothing now leaves a name its borrowed tensor, where it
/// left a null handle before. A `let` or a row loop on a path that was not
/// taken still made the name its owner, and the next binding freed what the
/// list held.
#[test]
fn a_binding_on_a_path_not_taken_does_not_make_a_borrow_an_owner() {
    let skipped = [
        "for i in range(0):\n    let m = ones([4])",
        "if false:\n    let m = ones([4])",
        "while let x = 0:\n    let m = ones([4])",
        "let go = 0\nwhile go > 0:\n    let m = ones([4])",
        "for i in range(0):\n    for m in ones([2, 4]):\n        pass",
        "if false:\n    for m in ones([2, 4]):\n        pass",
        "for m in ones([0, 4]):\n    pass",
    ];
    for path in skipped {
        let out = lines_of(&format!(
            r#"let l = [ones([4]) * 2.0]
let empty: List<Tensor> = []
let m = l[0]
for m in empty:
    pass
{path}
m = ones([4]) * 3.0
let z = ones([4]) * 7.0
print(l[0])
"#,
        ));
        assert_eq!(out, [TWOS], "{path}");
    }
    // The other branch of the same `if` or `match` starts where this one did.
    let out = lines_of(
        r#"let l = [ones([4]) * 2.0]
let empty: List<Tensor> = []
let m = l[0]
for m in empty:
    pass
if false:
    let m = ones([4])
else:
    m = ones([4]) * 3.0
match 1:
    case 0:
        let m = ones([4])
    case _:
        m = ones([4]) * 4.0
let z = ones([4]) * 7.0
print(l[0])
"#,
    );
    assert_eq!(out, [TWOS]);
}

/// No statement hold covers a value of unknown type, so binding a `match`
/// subject again in the arm freed what the arm's name was bound to.
#[test]
fn an_arm_name_survives_rebinding_an_untyped_subject() {
    let out = lines_of(
        r#"fn show(t: Tensor):
    print(t)

fn once(x) -> int:
    let d = x * 2.0
    match d:
        case v:
            d = x * 3.0
            let z = ones([4]) * 7.0
            show(v)
    let z2 = ones([4]) * 8.0
    show(d)
    return 0

fn branched(x, again: int) -> int:
    let d = x * 2.0
    for i in range(2):
        match d:
            case v:
                if again > 0:
                    d = x * 3.0
                let z = ones([4]) * 7.0
                show(v)
    return 0

once(ones([4]))
branched(ones([4]), 1)
branched(ones([4]), 0)
"#,
    );
    let threes = "tensor([3.0, 3.0, 3.0, 3.0])";
    assert_eq!(out, [TWOS, threes, TWOS, threes, TWOS, TWOS]);
}

/// A loop whose names are only read inside it takes no reference, and a name
/// that took its own before a branch or a loop still releases it: 4 MB tensors
/// over 200 turns.
#[test]
#[cfg(target_os = "linux")]
fn a_loop_that_only_reads_and_a_materialised_name_still_release() {
    runs_in_150_mb(
        r#"fn score(t: Tensor) -> float:
    return sum(t).item()

fn reads() -> float:
    let a = ones([1000000])
    let b = ones([1000000])
    let total = 0.0
    for i in range(200):
        for w in [a, b]:
            total += sum(w * 2.0).item() + score(w)
            print(w.shape)
        for w in [a]:
            total += w.sum().item()
        a = a * 1.0
        b = ones([1000000])
    return total

fn carried(x: Tensor, flag: int) -> float:
    let h = x
    for i in range(3):
        h = h * 1.0
    let g = x
    if flag > 0:
        g = g * 2.0
    return sum(h).item() + sum(g).item()

reads()
let x = ones([1000000])
let t = 0.0
for i in range(200):
    t += carried(x, i)
print("done")
"#,
    );
}

/// A function value takes no reference to what it is handed, whatever a loop
/// marks for its names, so a destructured name passed to one must still keep
/// its tensor when it is bound again.
#[test]
fn a_loop_over_what_a_function_value_returns_keeps_the_destructured_argument() {
    let out = lines_of(
        r#"let keep = |t: Tensor| [t]
let (w, v) = (ones([4]) * 2.0, ones([4]))
let b = ones([4])
for b in keep(w):
    pass
let c = ones([4])
for c in w |> keep:
    pass
let (w, v) = (ones([4]) * 9.0, ones([4]))
let z = ones([4]) * 7.0
print(b)
print(c)

let d = ones([4])
for i in range(3):
    let (x, y) = (ones([4]) * 2.0, ones([4]))
    if i == 0:
        for d in keep(x):
            pass
let z2 = ones([4]) * 7.0
print(d)
"#,
    );
    assert_eq!(out, [TWOS, TWOS, TWOS]);
}

/// A tensor the body assigns or returns has a reference of its own, and a
/// function proven to keep nothing of its argument needs none, so the list
/// takes none either: 4 MB tensors over 200 turns.
#[test]
#[cfg(target_os = "linux")]
fn a_loop_that_stores_or_hands_on_its_name_with_a_reference_still_releases() {
    runs_in_150_mb(
        r#"model M:
    last: Tensor = ones([4])

    fn run(self) -> float:
        let total = 0.0
        for i in range(200):
            let a = ones([1000000]) * 2.0
            for w in [a]:
                self.last = w
            total += sum(self.last).item()
        return total

fn ignore(t):
    let n = 1

fn pick() -> Tensor:
    for i in range(1):
        let a = ones([1000000]) * 2.0
        for w in [a]:
            return w
    return ones([4])

fn f() -> float:
    let best = ones([1000000])
    let total = 0.0
    for i in range(200):
        let a = ones([1000000]) * 2.0
        for w in [a]:
            ignore(w)
            best = w
        let t = pick()
        total += sum(t).item()
    return total + sum(best).item()

f()
M().run()
print("done")
"#,
    );
}

/// The list still takes its reference where the callee may keep its argument,
/// also where a function declared inside another has the name of a top-level
/// function or builtin that keeps nothing.
#[test]
fn a_loop_name_handed_to_a_function_that_keeps_it_outlives_its_source() {
    let out = lines_of(
        r#"model Box:
    held: Tensor = ones([4])

    fn put(self, t):
        self.held = t

fn same(t) -> Tensor:
    return t

fn wrapped(t) -> List<Tensor>:
    return [t]

fn append_to(t, kept: List<Tensor>):
    kept.append(t)

fn peek(t) -> List<Tensor>:
    let empty: List<Tensor> = []
    return empty

fn nested() -> int:
    fn peek(t) -> List<Tensor>:
        return [t]
    fn sum(t) -> List<Tensor>:
        return [t]
    let x: List<Tensor> = []
    let y: List<Tensor> = []
    for i in range(1):
        let a = ones([4]) * 2.0
        let b = ones([4]) * 3.0
        for w in [a]:
            x = peek(w)
        for w in [b]:
            y = sum(w)
    let z = ones([4]) * 7.0
    print(x[0])
    print(y[0])
    return 0

fn kept_by_callees() -> int:
    let box = Box()
    let r = ones([4])
    let l = [ones([4])]
    let kept: List<Tensor> = []
    for i in range(1):
        let a = ones([4]) * 2.0
        let b = ones([4]) * 3.0
        let c = ones([4]) * 2.0
        let d = ones([4]) * 3.0
        for w in [a]:
            box.put(w)
        for w in [b]:
            r = same(w)
        for w in [c]:
            l = wrapped(w)
        for w in [d]:
            append_to(w, kept)
    let z = ones([4]) * 7.0
    let z2 = ones([4]) * 8.0
    print(box.held)
    print(r)
    print(l[0])
    print(kept[0])
    return 0

nested()
kept_by_callees()
"#,
    );
    let threes = "tensor([3.0, 3.0, 3.0, 3.0])";
    assert_eq!(out, [TWOS, threes, TWOS, threes, TWOS, threes]);
}

/// The first rebinding of an untyped subject strands its tensor only where the
/// arm can still use its name afterwards: 4 MB tensors over 200 turns.
#[test]
#[cfg(target_os = "linux")]
fn an_arm_that_is_done_with_its_name_still_releases_the_subject() {
    runs_in_150_mb(
        r#"fn size(t: Tensor) -> float:
    return sum(t).item()

fn rebinds(x) -> int:
    let d = x * 2.0
    match d:
        case v:
            let n = size(v)
            for i in range(200):
                d = x * 3.0
    return 0

rebinds(ones([1000000]))
print("done")
"#,
    );
}

/// Where the arm can, in any of these ways, its name still reads the tensor.
#[test]
fn an_arm_name_used_after_its_untyped_subject_is_bound_again_still_reads() {
    let out = lines_of(
        r#"fn show(t: Tensor):
    print(t)

fn same(t) -> Tensor:
    return t

fn keep_it(t) -> int:
    return 0

fn through_a_local(x) -> int:
    let d = x * 2.0
    let out = [ones([4])]
    match d:
        case v:
            let keep_it = |t: Tensor| [t]
            out = keep_it(v)
            d = x * 3.0
            let z = ones([4]) * 7.0
            show(out[0])
    return 0

fn through_call(x) -> int:
    let d = x * 2.0
    match d:
        case v:
            d = same(v)
            d = x * 3.0
            let z = ones([4]) * 7.0
            show(v)
    return 0

fn aliased(x) -> int:
    let d = x * 2.0
    match d:
        case v:
            let k = v
            d = x * 3.0
            let z = ones([4]) * 7.0
            show(k)
    return 0

fn from_itself(x) -> int:
    let d = x * 2.0
    match d:
        case v:
            d = v * 2.0
            let z = ones([4]) * 7.0
            show(d)
    return 0

fn inside_an_if(x) -> int:
    let d = x * 2.0
    match d:
        case v:
            d = x * 3.0
            let z = ones([4]) * 7.0
            if true:
                print(sum(v).item())
    return 0

fn in_a_branch(x) -> int:
    let d = x * 2.0
    match d:
        case v:
            let y = if true:
                d = x * 3.0
                let z = ones([4]) * 7.0
                show(v)
                1
            else:
                2
            d = x * 4.0
    return 0

fn only_in_a_branch(x) -> int:
    let d = x * 2.0
    match d:
        case v:
            let y = if true:
                d = x * 3.0
                let z = ones([4]) * 7.0
                show(v)
                1
            else:
                2
    return 0

through_call(ones([4]))
aliased(ones([4]))
from_itself(ones([4]))
inside_an_if(ones([4]))
in_a_branch(ones([4]))
only_in_a_branch(ones([4]))
through_a_local(ones([4]))
"#,
    );
    let fours = "tensor([4.0, 4.0, 4.0, 4.0])";
    assert_eq!(out, [TWOS, TWOS, fours, "8", TWOS, TWOS, TWOS]);
}
