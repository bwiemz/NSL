//! A module's compile proves which of its functions and methods only read an
//! argument, following the calls it can name with its types. The modules
//! compiled after it take that in place of their own walk of the body, which
//! has no types, and release what they lent to the call: a list slot, a
//! temporary, a rebound parameter.
//!
//! Releasing too much is the worse failure, so most of this file is callees
//! that keep, return, store or capture what they are given. Their programs run
//! with `MALLOC_PERTURB_`, under which freed memory is overwritten at once,
//! and again under valgrind where it is installed, which fails on any read of
//! freed memory.
//!
//! The memory test runs built programs under an address-space limit that they
//! can only meet when the caches are released.

use std::path::Path;
use std::process::{Command, Output};

/// Runs `nsl` on `source`, written beside the modules `libs` it imports.
fn nsl(dir: &Path, libs: &[(&str, &str)], source: &str, args: &[&str], env: &[&str]) -> Output {
    for (name, text) in libs {
        std::fs::write(dir.join(format!("{name}.nsl")), text).unwrap();
    }
    let program = dir.join("program.nsl");
    std::fs::write(&program, source).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .arg(&program)
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"))
        .env("MALLOC_PERTURB_", "165")
        .envs(env.iter().map(|name| (name, "1")))
        .output()
        .unwrap()
}

#[track_caller]
fn succeeds(out: &Output, source: &str) -> String {
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        out.status.success(),
        "{:?}\n{stdout}\n{}\nprogram:\n{source}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    stdout
}

#[track_caller]
fn words_match(out: &Output, source: &str, expected: &str) {
    let stdout = succeeds(out, source);
    let lines: Vec<&str> = stdout.split_whitespace().collect();
    let wanted: Vec<&str> = expected.split_whitespace().collect();
    assert_eq!(lines, wanted, "program:\n{source}");
}

/// `source` prints `expected`, and on Linux does so under valgrind with no
/// invalid read or write.
#[track_caller]
fn prints(libs: &[(&str, &str)], source: &str, expected: &str) {
    let dir = tempfile::tempdir().unwrap();
    words_match(&nsl(dir.path(), libs, source, &["run"], &[]), source, expected);
    if cfg!(not(target_os = "linux")) {
        return;
    }
    let program = dir.path().join("prog");
    let args = ["build", "-o", program.to_str().unwrap()];
    succeeds(&nsl(dir.path(), libs, source, &args, &[]), source);
    let checked = Command::new("valgrind")
        .args(["--quiet", "--error-exitcode=9", "--leak-check=no"])
        .arg(&program)
        .current_dir(dir.path())
        .env("NSL_CPU_THREADS", "1")
        .env("NSL_NUM_THREADS", "1")
        .output();
    match checked {
        Ok(out) => words_match(&out, source, expected),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => panic!("valgrind: {e}"),
    }
}

/// A model that keeps what it is given in every way, and models that share a
/// method name, one keeping and one not.
const SUB: &str = r#"struct Holder:
    t: Tensor

model Sub:
    saved: Tensor = ones([4])
    seen: list<Tensor> = []

    fn kept(self) -> Tensor:
        return self.saved
    fn last(self) -> Tensor:
        return self.seen[len(self.seen) - 1]
    fn field(self, c: Tensor) -> Tensor:
        self.saved = c
        return c * 1.0
    fn append(self, c: Tensor) -> Tensor:
        self.seen.append(c)
        return c * 1.0
    fn dict_put(self, d: dict<str, Tensor>, c: Tensor) -> Tensor:
        d["x"] = c
        return c * 1.0
    fn boxed(self, c: Tensor) -> Holder:
        return Holder(t=c)
    fn closure(self, c: Tensor) -> (int) -> Tensor:
        return |i: int| c * float(i)
    fn back(self, c: Tensor) -> Tensor:
        return c
    fn reshaped(self, c: Tensor) -> Tensor:
        return c.reshape([2, 2])
    fn casted(self, c: Tensor) -> Tensor:
        return c.to(f32)
    fn contiguous_of(self, c: Tensor) -> Tensor:
        return c.contiguous()
    fn sliced(self, c: Tensor) -> Tensor:
        return c.slice(0, 0, 4)
    fn prefill(self, c: Tensor, cache: Tensor, has: bool) -> (Tensor, Tensor):
        if not has:
            return (c * 2.0, cache)
        return (c * 3.0, tensor_cat([cache, c], 0))
    fn prefill_view(self, c: Tensor, cache: Tensor, has: bool) -> (Tensor, Tensor):
        if not has:
            return (c * 2.0, cache.reshape([4]))
        return (c * 3.0, tensor_cat([cache, c], 0))
    fn read(self, c: Tensor) -> Tensor:
        return c * 2.0

model Reads:
    fn run(self, c: Tensor) -> Tensor:
        return c * 2.0

model Keeps:
    saved: Tensor = ones([4])
    fn run(self, c: Tensor) -> Tensor:
        self.saved = c
        return c * 2.0
    fn kept(self) -> Tensor:
        return self.saved

model Quiet:
    saved: Tensor = ones([4])
    @no_grad
    fn hold(self, c: Tensor) -> Tensor:
        self.saved = c
        return c * 2.0
    fn kept(self) -> Tensor:
        return self.saved

@no_grad
fn ng_back(c: Tensor) -> Tensor:
    return c

fn wrap(c: Tensor) -> Holder:
    return Holder(t=c)

fn lam(c: Tensor) -> (int) -> Tensor:
    return |i: int| c * float(i)

fn give(c: Tensor) -> Tensor:
    return c

fn apply(f: (Tensor) -> Tensor, c: Tensor) -> Tensor:
    return f(c)
"#;

/// A second library, which reaches `SUB` through typed fields, untyped
/// receivers, function values and names that shadow its functions.
const OUTER: &str = r#"from sub import Sub, Holder, Reads, Keeps, Quiet, give, apply, ng_back

struct Hook:
    f: (Tensor) -> Tensor

model Outer:
    sub: Sub = Sub()
    subs: [Sub; 2] = Sub()

    fn field(self, c: Tensor) -> Tensor:
        let r = self.sub.field(c)
        return r * 1.0
    fn append(self, c: Tensor) -> Tensor:
        let r = self.sub.append(c)
        return r * 1.0
    fn dict_put(self, d: dict<str, Tensor>, c: Tensor) -> Tensor:
        let r = self.sub.dict_put(d, c)
        return r * 1.0
    fn boxed(self, c: Tensor) -> Holder:
        let h = self.sub.boxed(c)
        return h
    fn closure(self, c: Tensor) -> (int) -> Tensor:
        let f = self.sub.closure(c)
        return f
    fn back(self, c: Tensor) -> Tensor:
        let r = self.sub.back(c)
        return r
    fn reshaped(self, c: Tensor) -> Tensor:
        let r = self.sub.reshaped(c)
        return r
    fn loop_field(self, c: Tensor) -> Tensor:
        let h = c * 0.0
        for s in self.subs:
            h = h + s.field(c)
        return h
    fn element_field(self, c: Tensor) -> Tensor:
        let r = self.subs[1].field(c)
        return r * 1.0
    fn stow(self, c: Tensor) -> Tensor:
        let r = self.field(c)
        return r * 1.0
    fn read(self, c: Tensor) -> Tensor:
        let r = self.sub.read(c)
        return r * 1.0

fn through_field(o: Outer, c: Tensor) -> Tensor:
    let r = o.field(c)
    return r * 1.0

fn through_back(o: Outer, c: Tensor) -> Tensor:
    let r = o.back(c)
    return r

fn rec_keep(s: Sub, c: Tensor, n: int) -> Tensor:
    if n > 0:
        let a = rec_keep(s, c, n - 1)
        return a * 1.0
    let b = s.field(c)
    return b * 1.0

fn rec_back(c: Tensor, n: int) -> Tensor:
    if n > 0:
        let a = rec_back(c, n - 1)
        return a
    return c

fn helper(c: Tensor) -> Tensor:
    return c * 1.0

fn nested_shadow(c: Tensor) -> Tensor:
    fn helper(x: Tensor) -> Tensor:
        return x
    let r = helper(c)
    return r

fn param_shadow(helper: (Tensor) -> Tensor, c: Tensor) -> Tensor:
    let r = helper(c)
    return r

fn local_shadow(c: Tensor) -> Tensor:
    let helper = give
    let r = helper(c)
    return r

fn via_value(c: Tensor) -> Tensor:
    let r = apply(give, c)
    return r

fn via_hook(h: Hook, c: Tensor) -> Tensor:
    let r = h.f(c)
    return r

fn untyped_run(obj, c: Tensor) -> Tensor:
    let r = obj.run(c)
    return r

fn typed_keeps(k: Keeps, c: Tensor) -> Tensor:
    let r = k.run(c)
    return r * 1.0

fn typed_reads(k: Reads, c: Tensor) -> Tensor:
    let r = k.run(c)
    return r * 1.0

fn quiet_hold(q: Quiet, c: Tensor) -> Tensor:
    let r = q.hold(c)
    return r * 1.0

fn decorated_back(c: Tensor) -> Tensor:
    let r = ng_back(c)
    return r

fn builtin_named(c: Tensor) -> Tensor:
    let r = give(c)
    return r
"#;

const CHURN: &str = r#"fn tot(t: Tensor) -> float:
    return sum(t).item()

fn churn():
    for i in range(8):
        let a = full([4], 999.0)
        let b = full([2, 2], 998.0)
        let s = sum(a).item() + sum(b).item()
"#;

/// One call: the lines before it, the call with `@` for the tensor it is
/// given, what is read afterwards, and the sum of that for each 1.0 of the
/// tensor's elements.
type Case = (&'static str, &'static str, &'static str, u32);

/// A program that makes every call once with a list slot that it then
/// overwrites and once with a temporary, taking the freed memory again before
/// it reads, over two rounds; and what it prints. `params` are passed to every
/// case from `main`.
fn program(head: &str, params: &str, args: &str, cases: &[Case]) -> (String, String) {
    let mut source = format!("{head}\n{CHURN}");
    for (i, (setup, call, read, _)) in cases.iter().enumerate() {
        let setup: String = setup.lines().map(|line| format!("    {line}\n")).collect();
        let lent = call.replace('@', "ks[0]");
        let fresh = call.replace('@', "full([4], float(r + 2))");
        source.push_str(&format!(
            "\nfn slot_{i}({params}, r: int):\n    let ks = [zeros([4])]\n{setup}    \
             ks[0] = full([4], float(r + 1))\n    {lent}\n    ks[0] = full([4], 0.5)\n    \
             churn()\n    print(tot({read}))\n\n\
             fn temp_{i}({params}, r: int):\n{setup}    {fresh}\n    churn()\n    \
             print(tot({read}))\n"
        ));
    }
    source.push_str("\nfn run_cases(");
    source.push_str(params);
    source.push_str(", r: int):\n");
    for i in 0..cases.len() {
        source.push_str(&format!("    slot_{i}({args}, r)\n    temp_{i}({args}, r)\n"));
    }
    let mut expected = String::new();
    for r in 0..2 {
        for (_, _, _, times) in cases {
            expected.push_str(&format!("{} {}\n", times * (r + 1), times * (r + 2)));
        }
    }
    (source, expected)
}

/// Every way a callee of another module keeps or hands back what it is given,
/// reached through a second library, then by the entry's own wrappers.
#[test]
fn what_a_callee_keeps_across_two_libraries_is_not_released() {
    let head = r#"from sub import Sub, Holder, Reads, Keeps, Quiet, wrap, lam, give, ng_back
from outer import Outer, Hook, through_field, through_back, rec_keep, rec_back, nested_shadow, param_shadow, local_shadow, via_value, via_hook, untyped_run, typed_keeps, typed_reads, quiet_hold, decorated_back, builtin_named

model Extra:
    saved: Tensor = ones([4])
    fn run(self, c: Tensor) -> Tensor:
        self.saved = c
        return c * 2.0

fn w_field(o: Outer, c: Tensor) -> Tensor:
    let r = o.field(c)
    return r * 1.0

fn w_back(o: Outer, c: Tensor) -> Tensor:
    let r = o.back(c)
    return r
"#;
    let cases: &[Case] = &[
        ("", "let x = o.field(@)", "o.sub.kept()", 4),
        ("", "let x = o.append(@)", "o.sub.last()", 4),
        (
            "let d: dict<str, Tensor> = {\"x\": zeros([4])}",
            "let x = o.dict_put(d, @)",
            "d[\"x\"]",
            4,
        ),
        ("", "let x = o.boxed(@)", "x.t", 4),
        ("", "let x = o.closure(@)", "x(1)", 4),
        ("", "let x = o.back(@)", "x", 4),
        ("", "let x = o.reshaped(@)", "x", 4),
        ("", "let x = o.loop_field(@)", "o.subs[0].kept()", 4),
        ("", "let x = o.loop_field(@)", "o.subs[1].kept()", 4),
        ("", "let x = o.element_field(@)", "o.subs[1].kept()", 4),
        ("", "let x = o.stow(@)", "o.sub.kept()", 4),
        ("", "let x = o.read(@)", "x", 8),
        ("", "let x = o.sub.casted(@)", "x", 4),
        ("", "let x = o.sub.contiguous_of(@)", "x", 4),
        ("", "let x = o.sub.sliced(@)", "x", 4),
        ("", "let x = through_field(o, @)", "o.sub.kept()", 4),
        ("", "let x = through_back(o, @)", "x", 4),
        ("", "let x = rec_keep(o.sub, @, 3)", "o.sub.kept()", 4),
        ("", "let x = rec_back(@, 3)", "x", 4),
        ("", "let x = nested_shadow(@)", "x", 4),
        ("", "let x = param_shadow(give, @)", "x", 4),
        ("", "let x = local_shadow(@)", "x", 4),
        ("", "let x = via_value(@)", "x", 4),
        ("let h = Hook(f=give)", "let x = via_hook(h, @)", "x", 4),
        ("let k = Keeps()", "let x = untyped_run(k, @)", "k.kept()", 4),
        ("let k = Keeps()", "let x = typed_keeps(k, @)", "k.kept()", 4),
        ("let k = Reads()", "let x = typed_reads(k, @)", "x", 8),
        // A model of the entry, passed into the library's untyped parameter.
        ("let k = Extra()", "let x = untyped_run(k, @)", "k.saved", 4),
        ("let q = Quiet()", "let x = quiet_hold(q, @)", "q.kept()", 4),
        ("", "let x = decorated_back(@)", "x", 4),
        ("", "let x = builtin_named(@)", "x", 4),
        ("", "let x = wrap(@)", "x.t", 4),
        ("", "let x = lam(@)", "x(1)", 4),
        ("", "let x = w_field(o, @)", "o.sub.kept()", 4),
        ("", "let x = w_back(o, @)", "x", 4),
    ];
    let (mut source, mut expected) = program(head, "o: Outer", "o", cases);
    // A result stored back over the argument, a cached method that returns
    // its cache or a view of it, and a parameter bound again.
    source.push_str(
        r#"
fn stored_back(o: Outer, r: int):
    let ks = [full([4], float(r + 1))]
    ks[0] = o.back(ks[0])
    churn()
    print(tot(ks[0]))

fn cached(k: Sub, r: int):
    let cache = [full([4], float(r + 1))]
    let (y0, k0) = k.prefill(ones([4]), cache[0], false)
    cache[0] = k0
    let (y1, k1) = k.prefill(ones([4]), cache[0], false)
    cache[0] = k1
    churn()
    print(tot(cache[0]))
    let (y2, k2) = k.prefill(ones([4]), cache[0], true)
    cache[0] = k2
    churn()
    print(tot(cache[0]))
    cache[0] = full([4], float(r + 2))
    let (y3, k3) = k.prefill_view(ones([4]), cache[0], false)
    cache[0] = full([4], 0.5)
    churn()
    print(tot(k3))

fn rebound(o: Outer, x: Tensor, r: int):
    let held = x
    let a = o.field(x)
    x = full([4], float(r + 1))
    let b = o.sub.back(x)
    x = full([4], 0.5)
    let c = o.read(x)
    x = full([4], 0.25)
    churn()
    print(tot(o.sub.kept()))
    print(tot(b))
    print(tot(c))
    print(tot(x))
    print(tot(held))

let o = Outer()
let k = Sub()
for r in range(2):
    run_cases(o, r)
for r in range(2):
    stored_back(o, r)
    cached(k, r)
    rebound(o, full([4], 7.0), r)
"#,
    );
    for r in 0..2 {
        let v = 4 * (r + 1);
        expected.push_str(&format!("{v} {v} {} {} 28 {v} 4 1 28\n", v + 4, v + 4));
    }
    prints(&[("sub", SUB), ("outer", OUTER)], &source, &expected);
}

/// Containers, closures, tuples, untyped parameters and function values in the
/// callee, each holding or handing back the argument.
const SHAPES: &str = r#"struct Box:
    t: Tensor
    n: int

model Keep:
    saved: Tensor = ones([4])
    items: list<Tensor> = []
    pairs: list<(Tensor, int)> = []
    maps: list<dict<str, Tensor>> = []
    fs: list<(int) -> Tensor> = []
    boxes: list<Box> = []

    fn pairs_in(self, c: Tensor):
        self.pairs.append((c, 1))
    fn pairs_out(self) -> Tensor:
        let (t, n) = self.pairs[len(self.pairs) - 1]
        return t
    fn nest_in(self, c: Tensor):
        self.maps.append({"k": c})
    fn nest_out(self) -> Tensor:
        return self.maps[len(self.maps) - 1]["k"]
    fn closure_in(self, c: Tensor):
        self.fs.append(|i: int| c * float(i))
    fn closure_out(self) -> Tensor:
        let f = self.fs[len(self.fs) - 1]
        return f(1)
    fn box_in(self, c: Tensor):
        let b = Box(t=c, n=2)
        self.boxes.append(b)
    fn box_out(self) -> Tensor:
        return self.boxes[len(self.boxes) - 1].t
    fn field_untyped(self, c):
        self.saved = c
    fn list_untyped(self, c):
        self.items.append(c)
    fn last(self) -> Tensor:
        return self.items[len(self.items) - 1]
    fn paired(self, c: Tensor) -> (Tensor, int):
        return (c, 1)
    fn listed(self, c: Tensor) -> list<Tensor>:
        return [c]
    fn mapped(self, c: Tensor) -> dict<str, Tensor>:
        return {"k": c}
    fn either(self, c: Tensor, flag: bool) -> Tensor:
        return c if flag else c * 1.0
    fn aliased(self, c: Tensor) -> (Tensor, int):
        let a = c
        return (a, 4)
    fn nested_pair(self, c: Tensor) -> (Tensor, (Tensor, int)):
        return (c * 2.0, (c, 3))

fn stash_pair(into: list<(Tensor, int)>, c: Tensor):
    into.append((c, 1))

fn stash_untyped(into: list<Tensor>, c):
    into.append(c)

fn set_box(b: Box, c):
    b.t = c

fn new_box(c) -> Box:
    return Box(t=c, n=2)

fn ident(t: Tensor) -> Tensor:
    return t

fn through(f: (Tensor) -> Tensor, c: Tensor) -> Tensor:
    return f(c)

fn via_lambda(c: Tensor) -> Tensor:
    let g = |t: Tensor| t
    return g(c)

fn pair_of_value(f: (Tensor) -> Tensor, c: Tensor) -> (Tensor, int):
    return (f(c), 1)

fn keep_of_value(into: list<Tensor>, f: (Tensor) -> Tensor, c: Tensor):
    into.append(f(c))

fn piped(c: Tensor) -> Tensor:
    return c |> ident
"#;

#[test]
fn what_an_imported_callee_stores_captures_or_returns_is_not_released() {
    let head = r#"from shapes import Keep, Box, stash_pair, stash_untyped, set_box, new_box, ident, through, via_lambda, pair_of_value, keep_of_value, piped

fn second_of(p: (Tensor, int)) -> Tensor:
    let (a, n) = p
    return a

fn first_of(xs: list<(Tensor, int)>) -> Tensor:
    let (a, n) = xs[len(xs) - 1]
    return a
"#;
    let cases: &[Case] = &[
        ("", "k.pairs_in(@)", "k.pairs_out()", 4),
        ("", "k.nest_in(@)", "k.nest_out()", 4),
        ("", "k.closure_in(@)", "k.closure_out()", 4),
        ("", "k.box_in(@)", "k.box_out()", 4),
        ("", "k.field_untyped(@)", "k.saved", 4),
        ("", "k.list_untyped(@)", "k.last()", 4),
        ("", "let (x, n) = k.paired(@)", "x", 4),
        ("", "let x = k.listed(@)", "x[0]", 4),
        ("", "let x = k.mapped(@)", "x[\"k\"]", 4),
        ("", "let x = k.either(@, true)", "x", 4),
        ("", "let (x, n) = k.aliased(@)", "x", 4),
        ("", "let (y, x) = k.nested_pair(@)", "second_of(x)", 4),
        ("let into: list<(Tensor, int)> = []", "stash_pair(into, @)", "first_of(into)", 4),
        ("let into: list<Tensor> = []", "stash_untyped(into, @)", "into[0]", 4),
        ("let b = Box(t=ones([1]), n=0)", "set_box(b, @)", "b.t", 4),
        ("", "let b = new_box(@)", "b.t", 4),
        ("", "let x = through(ident, @)", "x", 4),
        ("", "let x = via_lambda(@)", "x", 4),
        ("", "let (x, n) = pair_of_value(ident, @)", "x", 4),
        ("let into: list<Tensor> = []", "keep_of_value(into, ident, @)", "into[0]", 4),
        ("", "let x = piped(@)", "x", 4),
    ];
    let (mut source, expected) = program(head, "k: Keep", "k", cases);
    source.push_str("\nlet k = Keep()\nfor r in range(2):\n    run_cases(k, r)\n");
    prints(&[("shapes", SHAPES)], &source, &expected);
}

/// Two libraries that share a method name and a function name, one keeping and
/// one not, imported in either order, and entry names that shadow an imported
/// function.
#[test]
fn a_proof_follows_the_definition_a_call_reaches() {
    let reads = r#"model Reads:
    fn run(self, c: Tensor) -> Tensor:
        return c * 2.0

fn kv_step(c: Tensor) -> Tensor:
    return c * 2.0

fn p_step(c: Tensor) -> Tensor:
    let x = kv_step(c)
    return x * 1.0

fn dbl(c: Tensor) -> Tensor:
    return c * 2.0
"#;
    let keeps = r#"model Keeps:
    saved: Tensor = ones([4])
    fn run(self, c: Tensor) -> Tensor:
        self.saved = c
        return c * 2.0

fn kv_step(c: Tensor) -> Tensor:
    return c

fn q_step(c: Tensor) -> Tensor:
    let x = kv_step(c)
    return x
"#;
    let both = |first: &str, second: &str| {
        format!(
            "{first}\n{second}\n\nfn by_name(m, c: Tensor) -> Tensor:\n    \
             let r = m.run(c)\n    return r\n"
        )
    };
    let imports = [
        "from reads import Reads",
        "from keeps import Keeps",
        "from reads import p_step, dbl",
        "from keeps import q_step",
    ];
    for swapped in [false, true] {
        let [mut a, mut b, mut c, mut d] = imports;
        if swapped {
            std::mem::swap(&mut a, &mut b);
            std::mem::swap(&mut c, &mut d);
        }
        let third = both(a, b);
        let head = format!(
            r#"{a}
{b}
{c}
{d}
from third import by_name

fn give_back(t: Tensor) -> Tensor:
    return t

fn var_shadow(x: Tensor) -> Tensor:
    let dbl = give_back
    let r = dbl(x)
    return r

fn nested_shadow(x: Tensor) -> Tensor:
    fn dbl(t: Tensor) -> Tensor:
        return t
    let r = dbl(x)
    return r

fn param_shadow(dbl: (Tensor) -> Tensor, x: Tensor) -> Tensor:
    let r = dbl(x)
    return r
"#
        );
        let cases: &[Case] = &[
            ("let m = Reads()", "let x = by_name(m, @)", "x", 8),
            ("let m = Keeps()", "let x = by_name(m, @)", "m.saved", 4),
            ("let m = Keeps()", "let x = m.run(@)", "m.saved", 4),
            ("", "let x = p_step(@)", "x", 8),
            ("", "let x = q_step(@)", "x", 4),
            ("", "let x = dbl(@)", "x", 8),
            ("", "let x = var_shadow(@)", "x", 4),
            ("", "let x = nested_shadow(@)", "x", 4),
            ("", "let x = param_shadow(give_back, @)", "x", 4),
        ];
        let (mut source, expected) = program(&head, "n: int", "n", cases);
        source.push_str("\nfor r in range(2):\n    run_cases(0, r)\n");
        let libs = [("reads", reads), ("keeps", keeps), ("third", third.as_str())];
        prints(&libs, &source, &expected);
    }
}

/// A `grad` block over decoding with an imported decoder, whose slots are now
/// released, gives what it gives with nothing released, under both kinds of
/// AD.
#[test]
fn gradients_through_released_caches_are_unchanged() {
    let source = r#"from nsl.nn.decoder import DecoderBlock
from nsl.nn.rope import RotaryEmbedding

model Net:
    rotary: RotaryEmbedding = RotaryEmbedding(8, 64, 10000.0)
    block: DecoderBlock = DecoderBlock(16, 2, 2, 8, 24, 0.0, 1)

fn decode(m: Net, x: Tensor, steps: int) -> Tensor:
    let (c0, s0) = m.rotary.cos_sin(1)
    let (y0, k0, v0) = m.block.forward_cached(x, c0, s0, zeros([1]), zeros([1]), false)
    let k_caches = [k0]
    let v_caches = [v0]
    let total = y0 * 1.0
    for t in range(steps):
        let (c, s) = m.rotary.cos_sin_offset(1, t + 1)
        let (y, k, v) = m.block.forward_cached(x, c, s, k_caches[0], v_caches[0], true)
        k_caches[0] = k
        v_caches[0] = v
        total = total + y
    return sum(total * total)

let m = Net()
let x = full([1, 1, 16], 0.25)
for i in range(2):
    let (l, g) = grad(x):
        decode(m, x, 4)
    let junk = full([1, 1, 16], 99.0)
    print(l)
    print(g)
"#;
    let dir = tempfile::tempdir().unwrap();
    for flags in [&["run"][..], &["run", "--source-ad"]] {
        let kept = nsl(dir.path(), &[], source, flags, &["NSL_NO_ESCAPE_ANALYSIS"]);
        let expected = succeeds(&kept, source);
        let released = nsl(dir.path(), &[], source, flags, &[]);
        assert_eq!(succeeds(&released, source), expected, "{flags:?}");
    }
}

/// A shared library takes its own path through the imported modules, which
/// hands what each proves to the module that imports it.
#[test]
fn a_shared_library_of_an_imported_module_builds() {
    let libs = [("inner", "fn dbl(c: Tensor) -> Tensor:\n    return c * 2.0\n")];
    let source = "from inner import dbl\n\nfn go(n: int) -> float:\n    let ks = [ones([4])]\n    \
                  for i in range(n):\n        ks[0] = dbl(ks[0])\n    return sum(ks[0]).item()\n\n\
                  print(go(3))\n";
    let dir = tempfile::tempdir().unwrap();
    let library = dir.path().join("lib.so");
    let args = ["build", "--shared-lib", "-o", library.to_str().unwrap()];
    succeeds(&nsl(dir.path(), &libs, source, &args, &[]), source);
}

/// A KV decode over the stdlib's decoder kept every K and V tensor it
/// replaced (250 MB here) when the caller could not type the cached method:
/// wherever the loop is, and through a user's own function or block.
#[test]
#[cfg(target_os = "linux")]
fn kv_caches_of_an_imported_decoder_are_released() {
    let net = r#"from nsl.nn.decoder import DecoderBlock
from nsl.nn.rope import RotaryEmbedding

model Net:
    rotary: RotaryEmbedding = RotaryEmbedding(64, 512, 10000.0)
    block: DecoderBlock = DecoderBlock(64, 4, 4, 64, 64, 0.0, 1)
"#;
    // The prefill, then 500 steps with the K and V of each in list slots.
    let decode = |step: &str| {
        format!(
            r#"
@no_grad
fn decode(m: Net) -> float:
    let k_caches = []
    let v_caches = []
    let empty = zeros([1])
    let (c0, s0) = m.rotary.cos_sin(1)
    let x = ones([1, 1, 64])
    let (y0, k0, v0) = m.block.forward_cached(x, c0, s0, empty, empty, false)
    k_caches.append(k0)
    v_caches.append(v0)
    let total = 0.0
    for t in range(500):
        let (c, s) = m.rotary.cos_sin_offset(1, t + 1)
        let (y, k, v) = {step}
        k_caches[0] = k
        v_caches[0] = v
        total += float(k.shape[2])
    return total
"#
        )
    };
    let direct = "m.block.forward_cached(x, c, s, k_caches[0], v_caches[0], true)";
    let main = "\nlet m = Net()\nprint(decode(m))\n";
    let helper = r#"from nsl.nn.decoder import DecoderBlock

fn step(block: DecoderBlock, x: Tensor, c: Tensor, s: Tensor, k: Tensor, v: Tensor) -> (Tensor, Tensor, Tensor):
    let (y, k2, v2) = block.forward_cached(x, c, s, k, v, true)
    return (y, k2, v2)
"#;
    let stepped = "step(m.block, x, c, s, k_caches[0], v_caches[0])";
    let block = r#"from nsl.nn.decoder import DecoderBlock

model Blk:
    inner: DecoderBlock = DecoderBlock(64, 4, 4, 64, 64, 0.0, 1)

    fn forward_cached(self, x: Tensor, c: Tensor, s: Tensor, k: Tensor, v: Tensor, has: bool) -> (Tensor, Tensor, Tensor):
        let (y, k2, v2) = self.inner.forward_cached(x, c, s, k, v, has)
        return (y, k2, v2)
"#;
    let in_block = "from blk import Blk\n".to_string()
        + &net.replace("DecoderBlock = DecoderBlock(64, 4, 4, 64, 64, 0.0, 1)", "Blk = Blk()");
    // Everything in the entry; the model and its loop in a library; the step
    // in a second library that a library loop calls; a wrapper of the entry's
    // own; and the user's block between the decoder and the entry.
    let in_library = net.to_string() + &decode(direct);
    let helped = format!("from helper import step\n{net}{}", decode(stepped));
    let wrapper = helper.split_once("\n\n").unwrap().1;
    let programs: [(&[(&str, &str)], String); 5] = [
        (&[], format!("{net}{}{main}", decode(direct))),
        (&[("netlib", &in_library)], format!("from netlib import Net, decode\n{main}")),
        (
            &[("helper", helper), ("netlib", &helped)],
            format!("from netlib import Net, decode\n{main}"),
        ),
        (&[], format!("{net}\n{wrapper}{}{main}", decode(stepped))),
        (&[("blk", block)], format!("{in_block}{}{main}", decode(direct))),
    ];
    for (libs, source) in &programs {
        let dir = tempfile::tempdir().unwrap();
        let program = dir.path().join("prog");
        let args = ["build", "-o", program.to_str().unwrap()];
        succeeds(&nsl(dir.path(), libs, source, &args, &[]), source);
        let out = Command::new("sh")
            .arg("-c")
            .arg("ulimit -v 150000; exec ./prog")
            .current_dir(dir.path())
            .env("MALLOC_ARENA_MAX", "1")
            .env("NSL_CPU_THREADS", "1")
            .output()
            .unwrap();
        words_match(&out, source, "125750");
    }
}
