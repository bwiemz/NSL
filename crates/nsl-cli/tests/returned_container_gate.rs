//! A list or dict that one of the module's functions makes for its caller is
//! the caller's: it is freed as one the caller wrote out itself would be, when
//! the `let` runs again, when the name is assigned and when the function
//! returns. So is one passed to a function that only reads it, which until now
//! was never freed. Both facts come from the function's body. Each such list
//! or dict used to stay allocated until the program exited.
//!
//! Freeing too much is the worse failure, so most of this file is programs
//! that keep a list, a dict or a key some way a call could hide, and then read
//! it. What they print is what they printed before anything was freed. They
//! run with `MALLOC_PERTURB_`, under which freed memory is overwritten.
//!
//! The memory tests run a built program under an address-space limit that it
//! can only meet when the lists and dicts are freed.

use std::path::Path;
use std::process::{Command, Output};

fn stdlib() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib")
}

/// Write `modules` beside `source`, and give `args` the path of `source`.
fn nsl(dir: &Path, source: &str, modules: &[(&str, &str)], args: &[&str]) -> Output {
    for (name, module) in modules {
        std::fs::write(dir.join(name), module).unwrap();
    }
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
fn runs(source: &str, modules: &[(&str, &str)], args: &[&str], expected: &str) {
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), source, modules, args);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{:?}\n{stdout}\n{}\nprogram:\n{source}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(stdout.trim_end(), expected, "program:\n{source}");
}

#[track_caller]
fn prints((source, expected): (&str, &str)) {
    runs(source, &[], &["run"], expected);
}

/// Build `source` and run it with 150 MB of address space. One thread and one
/// allocator arena keep the baseline far below that on any machine.
#[cfg(target_os = "linux")]
#[track_caller]
fn runs_in_150_mb(source: &str, expected: &str) {
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("prog");
    let out = nsl(dir.path(), source, &[], &["build", "-o", program.to_str().unwrap()]);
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

#[test]
fn a_parameter_the_callee_keeps_is_not_freed() {
    prints(KEPT_BY_THE_CALLEE);
    prints(KEPT_FURTHER_DOWN);
    prints(KEPT_THE_LONG_WAY);
}

/// A call of a value, or of a nested or local function, is not a call of the
/// module's function of that name.
#[test]
fn a_name_that_is_not_the_function_has_none_of_its_facts() {
    prints(OF_THE_SAME_NAME);
    prints(THROUGH_A_VALUE);
    prints(A_NAME_TAKEN_LATER);
}

#[test]
fn a_result_that_something_else_holds_is_not_freed() {
    prints(HELD_ELSEWHERE);
    prints(PARAMETERS_HANDED_BACK);
    prints(RESULTS_STORED_AFTER);
    prints(PICKED_PARAMETERS);
    prints(FIELDS_AND_EARLY_RETURNS);
    prints(A_PARAMETER_PICKED_LATER);
    prints(TUPLES_STRUCTS_AND_CHOICES);
    prints(PARTLY_TYPED);
}

#[test]
fn keys_outlive_a_dict_a_function_made_walked_or_was_lent() {
    prints(MADE_AND_WALKED);
    prints(KEYS_HELD_AFTER_A_CALL);
    prints(DICTS_ASSIGNED_AGAIN);
}

#[test]
fn what_is_lent_or_made_still_reads_the_same() {
    prints(LENT_GROWN_AND_REASSIGNED);
    prints(IFS_AND_PIPES);
    prints(METHODS_AND_COMPREHENSIONS);
}

/// Imported functions have no facts, and a local or nested function of an
/// imported one's name is the one that is called.
#[test]
fn an_imported_function_has_no_facts() {
    let lib: &[(&str, &str)] = &[("lib.nsl", LIB), ("mid.nsl", MID)];
    runs(AFTER, lib, &["run"], "local reads\n[]");
    runs(BEFORE, lib, &["run"], "local reads\n[]");
    runs(VIAMID, lib, &["run"], "mid reads\n[]");
    runs(TOP_NESTED, lib, &["run"], "nested reads\n[]");
}

#[test]
fn a_grad_block_in_the_callee_or_the_caller_reads_as_before() {
    prints(GRAD_BLOCKS);
}

/// Under either flag no body frees a list for a call's sake.
#[test]
fn source_ad_and_linear_types_run_as_before() {
    for flag in ["--source-ad", "--linear-types"] {
        for (source, expected) in [KEPT_BY_THE_CALLEE, HELD_ELSEWHERE, MADE_AND_WALKED] {
            runs(source, &[], &["run", flag], expected);
        }
    }
}

/// The dict of counts and the list it was counted from, each step.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_bounded_for_pairs_counted_and_merged_by_functions() {
    runs_in_150_mb(MEM_COUNTS, "72877\n987545922");
}

#[test]
#[cfg(target_os = "linux")]
fn memory_is_bounded_for_dicts_a_function_makes() {
    runs_in_150_mb(MEM_MAKE, "499999500000");
}

#[test]
#[cfg(target_os = "linux")]
fn memory_is_bounded_for_lists_and_dicts_lent_to_functions() {
    runs_in_150_mb(MEM_LENT, "1004989950000");
    runs_in_150_mb(MEM_LISTS, "1999990000000\n5886");
}

/// A local of a function's name costs what is known of that function, and not
/// what the body frees besides.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_bounded_where_a_local_takes_a_functions_name() {
    runs_in_150_mb(MEM_SHADOW, "4999950000\n1");
}

/// A result of another kind than the name's other values is left alone, and
/// those are freed as before: a list, a string, a struct and a counted read.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_bounded_where_a_name_also_takes_a_result_of_another_kind() {
    prints(KINDS_APART);
    runs_in_150_mb(MEM_LIST_NAME, "20000000\n1");
    runs_in_150_mb(MEM_STR_NAME, "211888890\n2");
    runs_in_150_mb(MEM_STRUCT_NAME, "1500000\n2");
    runs_in_150_mb(MEM_READ_NAME, "499999500000\n1");
}

/// A name that holds `{...}`s and a dict a function made frees both, keys and
/// all, whether or not they share its slot.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_bounded_for_literal_dicts_beside_one_a_function_made() {
    prints(KEYS_BESIDE_A_RESULT);
    runs_in_150_mb(MEM_KEYS_BESIDE, "3000000\n1");
    runs_in_150_mb(MEM_KEYS_SAME_SLOT, "1\n3000000");
}

/// The keys go with a dict a function made, one lent to a function that walks
/// it, and one a `{...}` filled before a function's dict was assigned over it.
/// All were kept.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_bounded_for_the_keys_of_dicts_made_by_and_lent_to_functions() {
    runs_in_150_mb(MEM_KEYS_ACROSS_CALLS, "3999998000000");
    runs_in_150_mb(MEM_KEYS_OF_A_MIXED_NAME, "2000000");
}

/// Recursion that neither returns what its own call did nor hands a parameter
/// back to it leaves a function with its facts.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_bounded_around_recursion_that_carries_no_container() {
    runs_in_150_mb(MEM_RECURSION, "16000000");
}

/// Facts come through a chain of functions each declared before the one it
/// calls.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_bounded_through_a_chain_declared_caller_first() {
    let links: String = (0..40)
        .map(|i| {
            let next = i + 1;
            format!("fn len{i}(p: list<int>) -> int:\n    return len{next}(p)\n\n")
                + &format!("fn make{i}(n: int) -> list<int>:\n    return make{next}(n)\n\n")
        })
        .collect();
    let source = format!(
        "{links}fn len40(p: list<int>) -> int:\n    return len(p)\n\n\
         fn make40(n: int) -> list<int>:\n    return [n, n, n, n, n, n, n, n]\n\n\
         fn main():\n    let total = 0\n    for i in range(2000000):\n        \
         let xs = make0(i)\n        total += len0(xs)\n    print(total)\nmain()\n"
    );
    runs_in_150_mb(&source, "16000000");
}

/// Every way out of a body frees every slot. One with very many of both is
/// compiled without what is known of functions, so that its results and what
/// it lends get no slot, and the code does not grow as the square of its size.
#[test]
fn a_very_large_body_has_no_slots_for_the_sake_of_calls() {
    let n = 200;
    let arms: String = (0..n)
        .map(|i| {
            format!("    let a{i} = make({i})\n    if k == {i}:\n        return total(a{i})\n")
        })
        .collect();
    let source = format!(
        "fn make(i: int) -> list<int>:\n    return [i]\n\n\
         fn total(p: list<int>) -> int:\n    return p[0] + 1\n\n\
         fn pick(k: int) -> int:\n{arms}    return 0\n\n\
         fn main():\n    print(pick(7))\n    print(pick({n}))\nmain()\n"
    );
    prints((&source, "8\n0"));
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), &source, &[], &["build", "--dump-ir", "-o", "prog"]);
    let ir = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{ir}");
    // A free of each result on each way out would be some 40,000 calls.
    let calls = ir.lines().filter(|line| line.contains("call fn")).count();
    assert!((2 * n..6 * n).contains(&calls), "{calls} calls");
}

/// A field, a constructor, a list, a dict, a tuple, a literal, a comprehension, a
/// closure, another name and a `return` each keep what they were given.
const KEPT_BY_THE_CALLEE: (&str, &str) = (
    r#"struct Box:
    v: list<int>

fn field(b: Box, p: list<int>):
    b.v = p

fn ctor(p: list<int>) -> Box:
    return Box(v=p)

fn app(sink: list<list<int>>, p: list<int>):
    sink.append(p)

fn put(d: dict<str, list<int>>, p: list<int>):
    d["k"] = p

fn tup(p: list<int>) -> (list<int>, int):
    return (p, 1)

fn lit(p: list<int>) -> list<list<int>>:
    return [p, p]

fn comp(p: list<int>) -> list<list<int>>:
    return [p for i in range(2)]

fn clo(p: list<int>) -> (int) -> int:
    return |i: int| p[i]

fn alias(p: list<int>) -> list<int>:
    let q: list<int> = p
    return q

fn pick(p: list<int>, c: bool) -> list<int>:
    let out = [0]
    if c:
        out = p
    return out

fn either(p: list<int>, c: bool) -> list<int>:
    if c:
        let out = [0]
        return out
    return p

fn main():
    let b = Box(v=[0])
    let sink: list<list<int>> = []
    let d: dict<str, list<int>> = {}
    let boxes: list<Box> = []
    let held: list<list<int>> = []
    let lits: list<list<list<int>>> = []
    let fs: list<(int) -> int> = []
    for i in range(3):
        let a = [i, 1]
        field(b, a)
        let c = [i, 2]
        boxes.append(ctor(c))
        let e = [i, 3]
        app(sink, e)
        let f = [i, 4]
        put(d, f)
        let g = [i, 5]
        let t = tup(g)
        held.append(t[0])
        let h = [i, 6]
        lits.append(lit(h))
        let j = [i, 7]
        lits.append(comp(j))
        let k = [i, 8]
        fs.append(clo(k))
        let l = [i, 9]
        held.append(alias(l))
        let m = [i, 10]
        held.append(pick(m, true))
        let n = [i, 11]
        held.append(either(n, false))
    print(b.v)
    for x in boxes:
        print(x.v)
    print(sink)
    print(d["k"])
    print(held)
    print(lits)
    for g in fs:
        print(g(0) + g(1))
main()
"#,
    r#"[2, 1]
[0, 2]
[1, 2]
[2, 2]
[[0, 3], [1, 3], [2, 3]]
[2, 4]
[[0, 5], [0, 9], [0, 10], [0, 11], [1, 5], [1, 9], [1, 10], [1, 11], [2, 5], [2, 9], [2, 10], [2, 11]]
[[[0, 6], [0, 6]], [[0, 7], [0, 7]], [[1, 6], [1, 6]], [[1, 7], [1, 7]], [[2, 6], [2, 6]], [[2, 7], [2, 7]]]
8
9
10"#,
);

/// Through recursion, mutual recursion and a chain of calls, and by one parameter
/// of two that were given the same list.
const KEPT_FURTHER_DOWN: (&str, &str) = (
    r#"fn deep(sink: list<list<int>>, p: list<int>, n: int):
    if n > 0:
        deep(sink, p, n - 1)
    else:
        sink.append(p)

fn ping(d: dict<str, list<int>>, p: list<int>, n: int):
    if n > 0:
        pong(d, p, n - 1)

fn pong(d: dict<str, list<int>>, p: list<int>, n: int):
    if n > 0:
        ping(d, p, n - 1)
    else:
        d["k"] = p

fn leaf(sink: list<list<int>>, p: list<int>):
    sink.append(p)

fn mid(sink: list<list<int>>, p: list<int>):
    leaf(sink, p)

fn top(sink: list<list<int>>, p: list<int>):
    mid(sink, p)

fn second(k: list<int>, sink: list<list<int>>, p: list<int>):
    print(len(k))
    sink.append(p)

fn main():
    let sink: list<list<int>> = []
    let d: dict<str, list<int>> = {}
    for i in range(3):
        let a = [i]
        deep(sink, a, 3)
        let b = [i, i]
        ping(d, b, 3)
        print(d["k"])
        let c = [i, i, i]
        top(sink, c)
        let e = [i + 10]
        second(e, sink, e)
    print(sink)
main()
"#,
    r#"[0, 0]
1
[1, 1]
1
[2, 2]
1
[[0], [0, 0, 0], [10], [1], [1, 1, 1], [11], [2], [2, 2, 2], [12]]"#,
);

/// By a `match`, a method, `enumerate`, `reversed` and an if-expression, and a
/// result that one of several `return`s shares.
const KEPT_THE_LONG_WAY: (&str, &str) = (
    r#"model Holder:
    fn keep(self, sink: list<list<int>>, p: list<int>):
        sink.append(p)

fn by_match(sink: list<list<int>>, p: list<int>):
    match p:
        case q:
            sink.append(q)

fn by_method(h: Holder, sink: list<list<int>>, p: list<int>):
    h.keep(sink, p)

fn by_enum(sink: list<list<int>>, p: list<int>):
    for pair in enumerate([p]):
        sink.append(pair[1])

fn by_rev(sink: list<list<int>>, p: list<int>):
    for q in reversed([p]):
        sink.append(q)

fn by_ifexpr(sink: list<list<int>>, p: list<int>, c: bool):
    sink.append(p if c else [0])

fn early(n: int, reg: list<list<int>>) -> list<int>:
    let out = [n]
    if n == 0:
        return out
    if n == 1:
        reg.append(out)
        return out
    let other = [n, n]
    return other

fn main():
    let h = Holder()
    let sink: list<list<int>> = []
    let reg: list<list<int>> = []
    for i in range(3):
        let a = [i, 1]
        by_match(sink, a)
        let b = [i, 2]
        by_method(h, sink, b)
        let c = [i, 3]
        by_enum(sink, c)
        let d = [i, 4]
        by_rev(sink, d)
        let e = [i, 5]
        by_ifexpr(sink, e, true)
        let r = early(i, reg)
        print(r)
    print(sink)
    print(reg)
main()
"#,
    r#"[0]
[1]
[2, 2]
[[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [1, 1], [1, 2], [1, 3], [1, 4], [1, 5], [2, 1], [2, 2], [2, 3], [2, 4], [2, 5]]
[[1]]"#,
);

/// A lambda bound to the name of a function, and a nested function of one.
const OF_THE_SAME_NAME: (&str, &str) = (
    r#"fn mk() -> list<int>:
    return [1]

fn look(sink: list<list<int>>, p: list<int>):
    print(len(p))

fn outer(sink: list<list<int>>):
    fn look(sink: list<list<int>>, p: list<int>):
        sink.append(p)
    for i in range(3):
        let a = [i]
        look(sink, a)

fn main():
    let sink: list<list<int>> = []
    let g = [9]
    let mk = |x: int| g
    for i in range(3):
        let a = mk(i)
        a.append(i)
    print(g)
    outer(sink)
    print(sink)
main()
"#,
    r#"[9, 0, 1, 2]
[[0], [1], [2]]"#,
);

/// Functions passed as values, parameters and locals that hold them, and a pipe.
const THROUGH_A_VALUE: (&str, &str) = (
    r#"fn count(sink: list<list<int>>, p: list<int>) -> int:
    return len(p)

fn keep_i(sink: list<list<int>>, p: list<int>) -> int:
    sink.append(p)
    return len(sink)

fn apply(h: (list<list<int>>, list<int>) -> int, sink: list<list<int>>, p: list<int>) -> int:
    return h(sink, p)

fn use(count: (list<list<int>>, list<int>) -> int, sink: list<list<int>>, p: list<int>) -> int:
    return count(sink, p)

fn measure(p: list<int>) -> int:
    return len(p)

fn main():
    let sink: list<list<int>> = []
    for i in range(3):
        let a = [i, 1]
        print(apply(keep_i, sink, a))
        let b = [i, 2]
        let f = keep_i
        print(f(sink, b))
        let c = [i, 3]
        print(use(keep_i, sink, c))
        let e = [i, 4]
        print(e |> measure)
    let count = keep_i
    for i in range(2):
        let g = [i, 5]
        print(count(sink, g))
    print(sink)
main()
"#,
    r#"1
2
3
2
4
5
6
2
7
8
9
2
10
11
[[0, 1], [0, 2], [0, 3], [1, 1], [1, 2], [1, 3], [2, 1], [2, 2], [2, 3], [0, 5], [1, 5]]"#,
);

/// Results and parameters whose types are left open, or are not what is written.
const PARTLY_TYPED: (&str, &str) = (
    r#"fn same(v: list<int>) -> _:
    return v

fn same2(v: list<int>) -> list<_>:
    return v

fn cast(x) -> list<int>:
    return x

struct Box:
    v: int

fn main():
    let sink: list<list<int>> = []
    for i in range(3):
        let xs = [i, i]
        sink.append(same(xs))
        let ys = [i, i, i]
        sink.append(same2(ys))
    print(sink)
    let b = Box(v=7)
    for i in range(3):
        let r = cast(b)
    print(b.v)
main()
"#,
    r#"[[0, 0], [0, 0, 0], [1, 1], [1, 1, 1], [2, 2], [2, 2, 2]]
7"#,
);

/// Results that a list, a field, a closure or a second name holds too, a
/// parameter handed back, a list walked while it is replaced, and recursion.
const HELD_ELSEWHERE: (&str, &str) = (
    r#"struct Box:
    v: list<int>

fn also_reg(reg: list<list<int>>, i: int) -> list<int>:
    let out = [i]
    reg.append(out)
    return out

fn also_field(b: Box, i: int) -> list<int>:
    let out = [i]
    b.v = out
    return out

fn also_closure(fs: list<(int) -> int>, i: int) -> list<int>:
    let out = [i]
    fs.append(|x: int| out[0] + x)
    return out

fn also_alias(i: int) -> list<list<int>>:
    let out = [i]
    let other = out
    return [other, out]

fn getter(b: Box) -> list<int>:
    return b.v

fn grow(xs: list<int>) -> list<int>:
    let out = xs[0:]
    out.append(len(xs))
    return out

fn same(xs: list<int>) -> list<int>:
    return xs

fn words(n: int) -> list<str>:
    if n == 0:
        return []
    let out = words(n - 1)
    out.append("w" + str(n - 1))
    return out

fn main():
    let reg: list<list<int>> = []
    let b = Box(v=[0])
    let fs: list<(int) -> int> = []
    for i in range(3):
        let a = also_reg(reg, i)
        let c = also_field(b, i)
        let e = also_closure(fs, i)
        let f = getter(b)
        let g = same(a)
        g.append(100)
        print(len(a) + len(c) + len(e) + len(f) + len(g))
    print(reg)
    print(b.v)
    for f in fs:
        print(f(10))
    print(also_alias(4))
    let xs = [0]
    for i in range(3):
        xs = grow(xs)
    print(xs)
    let ys = [5]
    for x in ys:
        ys = grow(ys)
    print(ys)
    ys = [y + 1 for y in ys]
    print(ys)
    print(words(3))
main()
"#,
    r#"7
7
7
[[0, 100], [1, 100], [2, 100]]
[2]
10
11
12
[[4], [4]]
[0, 1, 2, 3]
[5, 1]
[6, 2]
["w0", "w1", "w2"]"#,
);

/// Keys of dicts that a function made, walked, or was lent, kept after the dict.
const MADE_AND_WALKED: (&str, &str) = (
    r#"fn mk(i: int) -> dict<str, int>:
    let d = {}
    d["k" + str(i)] = i
    return d

fn mk_walked(i: int, out: list<str>) -> dict<str, int>:
    let d = {}
    d["w" + str(i)] = i
    for k in d:
        out.append(k)
    return d

fn names(d: dict<str, int>, out: list<str>):
    for k in d:
        out.append(k)

fn first(d: dict<str, int>) -> str:
    for k in d:
        return k
    return ""

fn all_keys(d: dict<str, int>) -> list<str>:
    return [k for k in d]

fn grow(d: dict<str, int>):
    for k in d:
        d["y" + k] = 2

fn main():
    let out: list<str> = []
    let best = ""
    let got: list<str> = []
    let last: list<list<str>> = []
    for i in range(3):
        let a = mk(i)
        for k in a:
            best = k
            out.append(k)
        let b = mk_walked(i, out)
        let c = mk(i + 10)
        names(c, out)
        let e = mk(i + 20)
        got.append(first(e))
        let f = mk(i + 30)
        last.append(all_keys(f))
        let g = {}
        g["x"] = 1
        grow(g)
        for k in g:
            out.append(k)
    print(out)
    print(best)
    print(got)
    print(last)
main()
"#,
    r#"["k0", "w0", "k10", "x", "yx", "k1", "w1", "k11", "x", "yx", "k2", "w2", "k12", "x", "yx"]
k2
["k20", "k21", "k22"]
[["k30"], ["k31"], ["k32"]]"#,
);

const PARAMETERS_HANDED_BACK: (&str, &str) = (
    r#"fn same(xs: list<int>) -> list<int>:
    return xs

fn alias(xs: list<int>) -> list<int>:
    let ys: list<int> = xs
    return ys

fn either(f: bool, xs: list<int>) -> list<int>:
    if f:
        let out = [0]
        return out
    return xs

fn mixed(f: bool, xs: list<int>) -> list<int>:
    if f:
        let out = [0]
        return out
    else:
        let out = xs
        return out

fn main():
    let a = [1, 2, 3]
    for i in range(3):
        let b = same(a)
        let c = alias(a)
        let d = either(false, a)
        let e = mixed(false, a)
        print(len(b) + len(c) + len(d) + len(e))
    print(a)

main()
"#,
    r#"12
12
12
[1, 2, 3]"#,
);

const RESULTS_STORED_AFTER: (&str, &str) = (
    r#"fn mk(i: int) -> list<int>:
    return [i]

fn main():
    let g = [9]
    let keep: list<list<int>> = []
    for i in range(3):
        let t = mk(i)
        keep.append(t)
        let u: list<int> = t
        let v = mk(i)
        let w = v
        w.append(i)
        print(v)
    print(keep)
    let f = mk
    let h = f(5)
    print(h)

main()
"#,
    r#"[0, 0]
[1, 1]
[2, 2]
[[0], [1], [2]]
[5]"#,
);

const DICTS_ASSIGNED_AGAIN: (&str, &str) = (
    r#"fn tally(i: int) -> dict<str, int>:
    let d = {}
    d["a" + str(i)] = i
    return d

fn walked(i: int, out: list<str>) -> dict<str, int>:
    let d = {}
    d["w" + str(i)] = i
    for k in d:
        out.append(k)
    return d

fn main():
    let names: list<str> = []
    let last = ""
    for i in range(3):
        let d = tally(i)
        for k in d:
            last = k
        let e = walked(i, names)
        d = tally(i + 100)
        print(len(d) + len(e))
    print(last)
    print(names)

main()
"#,
    r#"2
2
2
a2
["w0", "w1", "w2"]"#,
);

const LENT_GROWN_AND_REASSIGNED: (&str, &str) = (
    r#"fn walk(d: dict<str, int>, out: list<str>):
    for k in d:
        out.append(k)

fn total(d: dict<str, int>) -> int:
    let t = 0
    for k in d:
        t += d[k]
    return t

fn reassigns(p: list<int>) -> list<int>:
    p = [9]
    return p

fn extend(p: list<int>):
    p.append(100)

fn main():
    let names: list<str> = []
    let acc = 0
    for i in range(3):
        let d = {}
        d["n" + str(i)] = i
        walk(d, names)
        acc += total(d)
        let xs = [i]
        extend(xs)
        let ys = reassigns(xs)
        print(xs)
        print(ys)
    print(names)
    print(acc)

main()
"#,
    r#"[0, 100]
[9]
[1, 100]
[9]
[2, 100]
[9]
["n0", "n1", "n2"]
3"#,
);

const PICKED_PARAMETERS: (&str, &str) = (
    r#"fn pick(a: list<int>, b: list<int>, c: bool) -> list<int>:
    if c:
        return a
    let out = [0]
    return out

fn main():
    let x = [1]
    for i in range(3):
        let z = pick(x, x, i < 2)
        z.append(3)
    print(x)

main()
"#,
    r#"[1, 3, 3]"#,
);

const FIELDS_AND_EARLY_RETURNS: (&str, &str) = (
    r#"struct Vocab:
    ids: list<int>

fn get(v: Vocab) -> list<int>:
    return v.ids

fn early(xs: list<int>, stop: bool) -> list<int>:
    if stop:
        return xs
    let out = []
    for x in xs:
        out.append(x + 1)
    return out

fn main():
    let v = Vocab(ids = [1, 2, 3])
    for i in range(3):
        let a = get(v)
        print(a)
    let ids = [0]
    for i in range(4):
        ids = early(ids, i % 2 == 0)
        print(ids)

main()
"#,
    r#"[1, 2, 3]
[1, 2, 3]
[1, 2, 3]
[0]
[1]
[1]
[2]"#,
);

const A_PARAMETER_PICKED_LATER: (&str, &str) = (
    r#"fn pick(v: list<int>) -> list<int>:
    let out = []
    if len(v) > 0:
        out = v
    return out

fn main():
    let src = [7]
    for i in range(3):
        let r = pick(src)
        r.append(i)
    print(src)

main()
"#,
    r#"[7, 0, 1, 2]"#,
);

const IFS_AND_PIPES: (&str, &str) = (
    r#"# pipes, parens, if-blocks, early returns, shadowing lambdas
fn mk(i: int) -> list<int>:
    return ([i, i])

fn mk2(i: int) -> list<int>:
    return (mk(i))

fn size(p: list<int>) -> int:
    return len(p)

fn keep_second(p: list<int>, sink: list<list<int>>):
    sink.append(p)

fn pick(c: bool, i: int) -> list<int>:
    if c:
        let out = [i]
        return out
    let out = mk(i + 1)
    out.append(7)
    return out

fn from_block(c: bool, p: list<int>) -> list<int>:
    let n = if c:
        if len(p) > 0:
            return p
        1
    else:
        2
    return [n]

fn main():
    let sink: list<list<int>> = []
    let kept: list<list<int>> = []
    for i in range(4):
        let a = (mk2(i))
        print(size((a)))
        let b = a |> size
        print(b)
        let c = [i, 9]
        keep_second(c, sink)
        let d = pick(i % 2 == 0, i)
        print(d)
        let e = [i, 5]
        let f = from_block(i % 2 == 0, e)
        f.append(1)
        kept.append(f)
        let g = [i, 6]
        let size = |p: list<int>| sink.append(p)
        size(g)
    print(sink)
    print(kept)
main()
"#,
    r#"2
2
[0]
2
2
[2, 2, 7]
2
2
[2]
2
2
[4, 4, 7]
[[0, 9], [0, 6], [1, 9], [1, 6], [2, 9], [2, 6], [3, 9], [3, 6]]
[[0, 5, 1], [2, 1], [2, 5, 1], [2, 1]]"#,
);

const KEYS_HELD_AFTER_A_CALL: (&str, &str) = (
    r#"# keys held after a callee walked a lent or returned dict
fn literal_keys(d: dict<str, int>, out: list<str>):
    for k in d:
        out.append(k)

fn pass_on(d: dict<str, int>, out: list<str>):
    literal_keys(d, out)

fn last_key(d: dict<str, int>) -> str:
    let best = ""
    for k in d:
        best = k
    return best

fn mk(i: int) -> dict<str, int>:
    let d = {}
    d["key" + str(i)] = i
    d["other" + str(i)] = i + 1
    return d

fn walked_inside(i: int, out: list<str>) -> dict<str, int>:
    let d = mk(i)
    for k in d:
        out.append(k)
    return d

fn chain(i: int, out: list<str>) -> dict<str, int>:
    return walked_inside(i, out)

fn mks(i: int) -> dict<str, str>:
    let d = {}
    d["a" + str(i)] = "v" + str(i)
    return d

fn main():
    let out: list<str> = []
    let best: list<str> = []
    let vals: list<str> = []
    for i in range(3):
        let d = {}
        d["lit" + str(i)] = i
        pass_on(d, out)
        let e = {"z": i}
        best.append(last_key(e))
        let f = chain(i, out)
        print(len(f))
        let g = mk(i + 50)
        best.append(last_key(g))
        let h = mks(i)
        vals.append(h["a" + str(i)])
    print(out)
    print(best)
    print(vals)
main()
"#,
    r#"2
2
2
["lit0", "key0", "other0", "lit1", "key1", "other1", "lit2", "key2", "other2"]
["z", "other50", "z", "other51", "z", "other52"]
["v0", "v1", "v2"]"#,
);

const METHODS_AND_COMPREHENSIONS: (&str, &str) = (
    r#"# methods, nested fns, comprehension, reassigned builders, list of str, inner lists
model Acc:
    fn run(self, n: int) -> int:
        let xs = build(n)
        let t = total(xs)
        xs = build(n + 1)
        return t + total(xs)

fn build(n: int) -> list<int>:
    let out = []
    fill(out, n)
    return out

fn fill(p: list<int>, n: int):
    for i in range(n):
        p.append(i)

fn total(p: list<int>) -> int:
    let t = 0
    for x in p:
        t += x
    return t

fn words(n: int) -> list<str>:
    let out = []
    for i in range(n):
        let s = "w" + str(i)
        out.append(s)
    return out

fn first(p: list<str>) -> str:
    return p[0]

fn join(p: list<str>) -> str:
    return ",".join(p)

fn wrap(n: int) -> list<str>:
    return words(n)

fn main():
    let a = Acc()
    let heads: list<str> = []
    let nested: list<list<int>> = []
    let fs: list<() -> int> = []
    for i in range(3):
        print(a.run(i + 3))
        let w = wrap(3)
        heads.append(first(w))
        print(join(w))
        let x = build(i + 2)
        nested.append(x)
        let y = build(i + 1)
        let z = y
        z.append(100)
        print(y)
        let c = build(3)
        fs.append(|| total(c))
        let q = [total(build(4)) for j in range(2)]
        print(q)
    print(heads)
    print(nested)
    for f in fs:
        print(f())
    let keep = build(2)
    for i in range(3):
        keep = build(len(keep) + 1)
    print(keep)
main()
"#,
    r#"9
w0,w1,w2
[0, 100]
[6, 6]
16
w0,w1,w2
[0, 1, 100]
[6, 6]
25
w0,w1,w2
[0, 1, 2, 100]
[6, 6]
["w0", "w0", "w0"]
[[0, 1], [0, 1, 2], [0, 1, 2, 3]]
3
3
3
[0, 1, 2, 3, 4]"#,
);

const TUPLES_STRUCTS_AND_CHOICES: (&str, &str) = (
    r#"# a list that a function returns through a struct, a tuple, a dict: kept
struct Box:
    v: list<int>

fn mk(i: int) -> list<int>:
    return [i]

fn boxed(i: int) -> Box:
    let x = mk(i)
    return Box(v=x)

fn paired(i: int) -> (list<int>, int):
    let x = mk(i)
    return (x, i)

fn kept_in(d: dict<str, list<int>>, i: int) -> list<int>:
    let x = mk(i)
    d["k" + str(i)] = x
    return x

fn either(i: int, p: list<int>) -> list<int>:
    let x = mk(i)
    let y = x if i > 0 else p
    return y

fn walked(i: int) -> list<int>:
    let out = mk(i)
    for v in out:
        out = mk(v + 1)
    return out

fn main():
    let boxes: list<Box> = []
    let d: dict<str, list<int>> = {}
    let base = [99]
    for i in range(3):
        boxes.append(boxed(i))
        let t = paired(i)
        print(t)
        let k = kept_in(d, i)
        k.append(1)
        let e = either(i, base)
        e.append(i)
        print(walked(i))
    for b in boxes:
        print(b.v)
    print(d["k0"])
    print(d["k2"])
    print(base)
main()
"#,
    r#"([0], 0)
[1]
([1], 1)
[2]
([2], 2)
[3]
[0]
[1]
[2]
[0, 1]
[2, 1]
[99, 0]"#,
);

const A_NAME_TAKEN_LATER: (&str, &str) = (
    r#"# one name of the body is a function's: that function's facts are not used
# there, and everything else is as it was
fn make(i: int) -> list<int>:
    return [i]

fn other(i: int) -> list<int>:
    return [i, i]

fn main():
    let kept: list<list<int>> = []
    let g = [7]
    for i in range(3):
        let a = make(i)
        kept.append(a)
        let b = other(i)
        print(len(b))
    for i in range(2):
        let make = |k: int| g
        let c = make(i)
        c.append(i)
    print(g)
    print(kept)
main()
"#,
    r#"2
2
2
[7, 0, 1]
[[0], [1], [2]]"#,
);

const GRAD_BLOCKS: (&str, &str) = (
    r#"# a callee and a caller that each hold a grad block: neither uses what is
# known of functions, and what they keep stays
fn make(i: int) -> list<int>:
    return [i, i + 1]

fn inside(sink: list<list<int>>, p: list<int>, x: Tensor) -> list<int>:
    let (loss, g) = grad(x):
        sink.append(p)
        (x * x).sum()
    return [len(sink)]

fn main():
    let sink: list<list<int>> = []
    let held: list<list<int>> = []
    for i in range(3):
        let x = full([2], 2.0)
        let a = make(i)
        let n = inside(sink, a, x)
        print(n)
        let b = make(i + 10)
        let (loss, g) = grad(x):
            held.append(b)
            (x * x).sum()
        print(len(b))
    print(sink)
    print(held)
main()
"#,
    r#"[1]
2
[2]
2
[3]
2
[[0, 1], [1, 2], [2, 3]]
[[10, 11], [11, 12], [12, 13]]"#,
);

const LIB: &str = r#"fn use_it(v: list<int>, sink: list<list<int>>):
    print("lib keeps")
    sink.append(v)
"#;
const MID: &str = r#"from lib import use_it

fn use_it(v: list<int>, sink: list<list<int>>):
    print("mid reads")

fn go(sink: list<list<int>>):
    let xs = [2]
    use_it(xs, sink)
"#;
const AFTER: &str = r#"fn use_it(v: list<int>, sink: list<list<int>>):
    print("local reads")

from lib import use_it

fn main():
    let sink: list<list<int>> = []
    let xs = [1]
    use_it(xs, sink)
    print(sink)
main()
"#;
const BEFORE: &str = r#"from lib import use_it

fn use_it(v: list<int>, sink: list<list<int>>):
    print("local reads")

fn main():
    let sink: list<list<int>> = []
    let xs = [1]
    use_it(xs, sink)
    print(sink)
main()
"#;
const VIAMID: &str = r#"from mid import go

fn main():
    let sink: list<list<int>> = []
    go(sink)
    print(sink)
main()
"#;
const TOP_NESTED: &str = r#"from lib import use_it

fn main():
    fn use_it(v: list<int>, sink: list<list<int>>):
        print("nested reads")
    let sink: list<list<int>> = []
    let xs = [1]
    use_it(xs, sink)
    print(sink)
main()
"#;

#[cfg(target_os = "linux")]
const MEM_COUNTS: &str = r#"# m.nsl: pairs counted and merged by two functions, a hundred times over
fn get_stats(ids: list<int>) -> dict<str, int>:
    let stats = {}
    for i in range(len(ids) - 1):
        let key = str(ids[i]) + "," + str(ids[i + 1])
        if key in stats:
            stats[key] += 1
        else:
            stats[key] = 1
    return stats

fn merge(ids: list<int>, a: int, b: int, idx: int) -> list<int>:
    let out: list<int> = []
    let i = 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
            out.append(idx)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out

fn main():
    let ids: list<int> = []
    for i in range(200000):
        ids.append(i % 64 + i % 3)
    for m in range(100):
        let stats = get_stats(ids)
        let best = ""
        let count = 0
        for k in stats:
            if stats[k] > count:
                count = stats[k]
                best = k
        let parts = best.split(",")
        ids = merge(ids, int(parts[0]), int(parts[1]), 66 + m)
    let h = 0
    for i in range(len(ids)):
        h = (h * 31 + ids[i]) % 1000000007
    print(len(ids))
    print(h)
main()
"#;

#[cfg(target_os = "linux")]
const MEM_MAKE: &str = r#"# a dict made by a function, walked and dropped
fn make(i: int) -> dict<str, int>:
    let d = {}
    d["a"] = i
    return d

fn main():
    let total = 0
    for i in range(1000000):
        let d = make(i)
        for k in d:
            total += d[k]
    print(total)
main()
"#;

#[cfg(target_os = "linux")]
const MEM_LENT: &str = r#"# a list and a dict that are lent to callees and then dropped
fn total(xs: list<int>) -> int:
    let t = 0
    for x in xs:
        t += x
    return t

fn sum_of(d: dict<str, int>) -> int:
    let t = 0
    for k in d:
        t += d[k]
    return t

fn main():
    let sum = 0
    for i in range(100000):
        let xs = [i for j in range(200)]
        sum += total(xs)
        let d = {}
        d["a"] = i
        sum += sum_of(d)
    print(sum)
main()
"#;

#[cfg(target_os = "linux")]
const MEM_LISTS: &str = r#"fn build(n: int) -> list<int>:
    let out = []
    for i in range(n):
        out.append(i)
    return out

fn total(xs: list<int>) -> int:
    let t = 0
    for x in xs:
        t += x
    return t

fn main():
    let sum = 0
    let kept = build(10)
    for i in range(100):
        let xs = build(200000)
        sum += total(xs)
        kept = build(10 + i)
    print(sum)
    print(total(kept))
main()
"#;

#[cfg(target_os = "linux")]
const MEM_SHADOW: &str = r#"# `other` is also a local of the body: only what is known of `other` is left
# unused there
fn make(i: int) -> list<int>:
    return [i for j in range(200)]

fn other(i: int) -> int:
    return i

fn main():
    let sum = 0
    for i in range(100000):
        let xs = make(i)
        sum += xs[0]
    let g = 0
    let other = |k: int| g + k
    print(sum)
    print(other(1))
main()
"#;

/// Each name takes values of one kind from `{...}`, `[...]` and reads, and of
/// another from a function, in blocks of their own.
const KINDS_APART: (&str, &str) = (
    r#"fn words(out: list<str>) -> list<str>:
    let w = ["x", "y"]
    out.append(w[0])
    return w

fn make(i: int) -> dict<str, int>:
    return {"zz": i}

fn main():
    let seen: list<str> = []
    let rows: list<list<int>> = [[0], [0]]
    for i in range(3):
        if i > 0:
            let x = [i, i + 1]
            print(x)
            let n = rows[0]
            print(n)
        if i > 1:
            let x = make(i)
            print(x)
            let n = words(seen)
            print(n)
        let row = [i]
        rows[0] = row
    let y = [1]
    print(y)
    y = [2]
    print(y)
    print(seen)
    print(rows)
main()
"#,
    r#"[1, 2]
[0]
[2, 3]
[1]
{"zz": 2}
["x", "y"]
[1]
[2]
["x"]
[[2], [0]]"#,
);

#[cfg(target_os = "linux")]
const MEM_LIST_NAME: &str = r#"fn make() -> dict<str, int>:
    return {"zz": 1}

fn main():
    let acc = 0
    for i in range(1000000):
        let x = [i for j in range(20)]
        acc += len(x)
    print(acc)
    if acc > 0:
        let x = make()
        print(len(x))
main()
"#;

#[cfg(target_os = "linux")]
const MEM_STR_NAME: &str = r#"fn words() -> list<str>:
    return ["a", "b"]

fn main():
    let acc = 0
    for i in range(3000000):
        let s = "a line long enough that keeping every one of them shows, number " + str(i)
        acc += len(s)
    print(acc)
    if acc > 0:
        let s = words()
        print(len(s))
main()
"#;

#[cfg(target_os = "linux")]
const MEM_STRUCT_NAME: &str = r#"struct P:
    a: int
    b: int
    c: int
    d: int
    e: int
    f: int
    g: int
    h: int

fn words() -> list<str>:
    return ["a", "b"]

fn main():
    let acc = 0
    for i in range(3000000):
        let p = P(a=i, b=i, c=i, d=i, e=i, f=i, g=i, h=i)
        acc += p.h % 2
    print(acc)
    if acc > 0:
        let p = words()
        print(len(p))
main()
"#;

#[cfg(target_os = "linux")]
const MEM_READ_NAME: &str = r#"fn make() -> dict<str, int>:
    return {"zz": 1}

fn main():
    let acc = 0
    let rows: list<list<int>> = [[0], [0], [0], [0]]
    for i in range(1000000):
        let row = [i for j in range(30)]
        rows[i % 4] = row
        let n = rows[i % 4]
        acc += n[0]
    print(acc)
    if acc > 0:
        let n = make()
        print(len(n))
main()
"#;

/// A name's literal dicts share a slot, or not, with one a function made and
/// walked, whose keys a list still holds.
const KEYS_BESIDE_A_RESULT: (&str, &str) = (
    r#"fn walked(i: int, out: list<str>) -> dict<str, int>:
    let d = {}
    d["key number " + str(i)] = i
    for k in d:
        out.append(k)
    return d

fn same(d: dict<str, int>) -> dict<str, int>:
    return d

fn main():
    let keys: list<str> = []
    for i in range(3):
        let d = {"own " + str(i): i}
        print(d)
        d = walked(i, keys)
        print(d)
    for i in range(3, 6):
        if i > 0:
            let e = {"lit " + str(i): i}
            print(e)
        if i > 1:
            let e = walked(i, keys)
            print(e)
    let base = {"base": 0}
    for i in range(6, 9):
        let f = same(base)
        f = walked(i, keys)
        print(f)
    let junk = []
    for i in range(100):
        junk.append("overwrite " + str(i))
    print(keys)
main()
"#,
    r#"{"own 0": 0}
{"key number 0": 0}
{"own 1": 1}
{"key number 1": 1}
{"own 2": 2}
{"key number 2": 2}
{"lit 3": 3}
{"key number 3": 3}
{"lit 4": 4}
{"key number 4": 4}
{"lit 5": 5}
{"key number 5": 5}
{"key number 6": 6}
{"key number 7": 7}
{"key number 8": 8}
["key number 0", "key number 1", "key number 2", "key number 3", "key number 4", "key number 5", "key number 6", "key number 7", "key number 8"]"#,
);

#[cfg(target_os = "linux")]
const MEM_KEYS_BESIDE: &str = r#"fn make() -> dict<str, int>:
    return {"zz": 1}

fn main():
    let acc = 0
    for i in range(3000000):
        let d = {"a rather long key, one whose leak would show soon enough if it were kept": i}
        acc += len(d)
    print(acc)
    if acc > 0:
        let d = make()
        print(len(d))
main()
"#;

#[cfg(target_os = "linux")]
const MEM_KEYS_SAME_SLOT: &str = r#"fn make() -> dict<str, int>:
    return {"zz": 1}

fn main():
    let acc = 0
    let d: dict<str, int> = {}
    for i in range(3000000):
        d = {"a rather long key, one whose leak would show soon enough if it were kept": i}
        acc += len(d)
    if acc > 0:
        d = make()
        print(len(d))
    print(acc)
main()
"#;

#[cfg(target_os = "linux")]
const MEM_KEYS_ACROSS_CALLS: &str = r#"fn make(i: int) -> dict<str, int>:
    let d = {}
    d["a rather long key that a function made and its caller walks, then drops"] = i
    return d

fn walk(d: dict<str, int>) -> int:
    let t = 0
    for k in d:
        t += d[k]
    return t

fn main():
    let total = 0
    for i in range(2000000):
        let d = make(i)
        for k in d:
            total += d[k]
        let e = {"a rather long key that a literal makes and a function walks, then drops": i}
        total += walk(e)
    print(total)
main()
"#;

#[cfg(target_os = "linux")]
const MEM_KEYS_OF_A_MIXED_NAME: &str = r#"fn make(i: int) -> dict<str, int>:
    return {"zz": i}

fn main():
    let acc = 0
    for i in range(2000000):
        let d = {"a": i}
        d = make(i)
        acc += len(d)
    print(acc)
main()
"#;

#[cfg(target_os = "linux")]
const MEM_RECURSION: &str = r#"fn mk(n: int) -> list<int>:
    if n > 0:
        mk(n - 1)
    return [n, n, n, n, n, n, n, n]

fn peek(p: list<int>, n: int) -> int:
    if n > 0:
        return peek([0], n - 1) + len(p)
    return len(p)

fn main():
    let acc = 0
    for i in range(1000000):
        let r = mk(0)
        let s = [i, i, i, i, i, i, i, i]
        acc += peek(s, 0) + len(r)
    print(acc)
main()
"#;
