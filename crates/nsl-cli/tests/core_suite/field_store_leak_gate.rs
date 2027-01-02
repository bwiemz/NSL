//! A field of a model that is stored into over and over: the tensor each store
//! replaces is freed, in a loop and in a train step, and what was read from the
//! field before the store stays valid.
//!
//! As in `result_temporaries_leak_gate`, the memory tests run under an
//! address-space limit that they can only meet when the tensors are freed.

use std::path::Path;
use std::process::{Command, Output};

fn nsl(dir: &Path, source: &str, args: &[&str]) -> Output {
    let program = dir.join("program.nsl");
    std::fs::write(&program, source).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .arg(&program)
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"))
        // Freed memory is overwritten, so a tensor freed too early shows.
        .env("MALLOC_PERTURB_", "165")
        .output()
        .unwrap()
}

const BOTH_AD: [&[&str]; 2] = [&[], &["--source-ad"]];

#[track_caller]
fn prints(source: &str, expected: &str) {
    for flags in BOTH_AD {
        let dir = tempfile::tempdir().unwrap();
        let out = nsl(dir.path(), source, &[&["run"], flags].concat());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "{flags:?}: {:?}\n{stdout}\n{}\nprogram:\n{source}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(stdout.trim_end(), expected.trim_end(), "{flags:?} program:\n{source}");
    }
}

/// Build `source` and run it with 150 MB of address space, on one thread and
/// one allocator arena.
#[cfg(target_os = "linux")]
#[track_caller]
fn runs_in_150_mb(source: &str) {
    runs_in_150_mb_with_library("", source);
}

/// The same for a program beside a module `lib`.
#[cfg(target_os = "linux")]
#[track_caller]
fn runs_in_150_mb_with_library(library: &str, source: &str) {
    for flags in BOTH_AD {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("lib.nsl"), library).unwrap();
        let program = dir.path().join("prog");
        let args = [&["build", "-o", program.to_str().unwrap()], flags].concat();
        let out = nsl(dir.path(), source, &args);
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
            "{flags:?}: {:?}\n{}\nprogram:\n{source}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// 1 MB tensors, 300 times over: 300 MB for each store that frees nothing.
#[test]
#[cfg(target_os = "linux")]
fn computed_tensors_stored_in_a_field_are_freed() {
    runs_in_150_mb(
        r#"model M:
    a: Tensor = ones([512, 512])
    b: Tensor = ones([512, 512])
    c: Tensor = ones([512, 512])
    d: Tensor = ones([512, 512])
    e: Tensor = ones([512, 512])

    fn next(self) -> Tensor:
        return self.d * 0.5

    fn keep(self, x: Tensor):
        self.e = tanh(self.e + x)

let m = M()
let x = ones([512, 512])
for i in range(300):
    m.a = clamp(m.a, -1.0, 0.9)
    m.b = m.b * 0.5 + x
    m.c *= 0.5
    m.d = m.next()
    m.keep(x)
print("done")
"#,
    );
}

/// The weight, and a field no gradient reaches, assigned once a step.
#[test]
#[cfg(target_os = "linux")]
fn a_train_step_that_assigns_fields_does_not_grow() {
    for (step, callback) in [
        ("", "m.w = clamp(m.w, -1.0, 1.0)"),
        ("", "m.w *= 0.999"),
        ("", "m._average = m._average * 0.9 + m.w * 0.1"),
        ("m.w = m.w * 0.999", "let seen = 0"),
    ] {
        runs_in_150_mb(&format!(
            r#"model Net:
    w: Tensor = ones([512, 512]) * 0.001
    _average: Tensor = zeros([512, 512])

    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

let m = Net()
let x = ones([2, 512])

train(model = m, epochs = 300):
    optimizer: SGD(lr = 0.001)
    step(batch):
        {step}
        let loss = mean(m.forward(x))
    callbacks:
        on_step(step, loss):
            {callback}
print("done")
"#
        ));
    }
}

/// What was read from the field before a store that now frees the tensor.
#[test]
fn what_was_read_from_a_field_outlives_the_store() {
    prints(
        r#"model M:
    w: Tensor = ones([4])

    fn read(self) -> Tensor:
        return self.w

    fn swap(self) -> Tensor:
        self.w = self.w * 2.0
        return ones([4])

fn same(t: Tensor) -> Tensor:
    return t

fn main():
    let m = M()
    let kept = []
    for i in range(3):
        let named = m.w
        let returned = m.read()
        let view = m.w.reshape([2, 2])
        kept.append(m.w)
        m.w = m.w + 1.0
        let other = ones([4]) * 100.0
        m.w = same(m.w)
        m.w = same(m.w * 1.0)
        m.w = m.w.reshape([4])
        let again = ones([4]) * 100.0
        print(named.sum().item() + returned.sum().item() + view.sum().item())
        print((m.w + m.swap()).sum().item())
    for t in kept:
        print(t.sum().item())

main()
"#,
        "12\n12\n48\n24\n120\n48\n4\n16\n40",
    );
}

/// A list, dict or struct with a name that was built from the field. It holds
/// the tensor after the store, also one made in a call, in the same statement
/// or a later one.
#[test]
fn a_container_built_from_a_field_outlives_the_store() {
    prints(
        r#"model M:
    w: Tensor = ones([4])

    fn moved(self) -> Tensor:
        self.w = self.w * 2.0
        return ones([4])

    fn named(self) -> Tensor:
        let n = self.w * 2.0
        self.w = n
        n = zeros([4])
        return ones([4])

struct Box:
    t: Tensor

fn pair(m: M) -> List<Tensor>:
    return [m.w, (m.w)]

fn main():
    let m = M()
    let xs = [m.w, m.moved(), m.w]
    let ys = [(m.w), m.named()]
    let d = {"a": m.w}
    let b = Box(t=m.w)
    let p = pair(m)
    let i = m.named()
    let j = m.moved()
    let other = ones([4]) * 100.0
    print(xs[0].sum().item() + xs[2].sum().item())
    print(ys[0].sum().item())
    print(d["a"].sum().item())
    print(b.t.sum().item())
    print(p[0].sum().item() + p[1].sum().item())

main()
"#,
        "12\n8\n16\n16\n32",
    );
}

/// [`prints`] for a program that imports `lib.nsl`.
#[track_caller]
fn prints_with_library(library: &str, source: &str, expected: &str) {
    for flags in BOTH_AD {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("lib.nsl"), library).unwrap();
        let out = nsl(dir.path(), source, &[&["run"], flags].concat());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "{flags:?}: {:?}\n{stdout}\n{}\nprogram:\n{source}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(stdout.trim_end(), expected.trim_end(), "{flags:?} program:\n{source}");
    }
}

/// The library stores into no field; the program that imports it does. What
/// the library reads from the field outlives those stores all the same: in a
/// container, under a name, and as the left side of an operator whose right
/// side stores.
#[test]
fn a_library_holds_a_field_the_program_stores_into() {
    prints_with_library(
        r#"model Cell:
    w: Tensor = ones([4])

struct Snap:
    t: Tensor

fn snap(m: Cell) -> Snap:
    return Snap(t=m.w)

fn kept(m: Cell, other: (int) -> int) -> Tensor:
    let old = m.w
    let k = other(1)
    let z = ones([4]) * 7.0
    return old * 1.0

fn times(m: Cell, other: (int) -> Tensor) -> Tensor:
    return m.w * other(1)
"#,
        r#"from lib import Cell, Snap, snap, kept, times

fn put(m: Cell, k: int) -> int:
    m.w = m.w * 3.0
    return k

fn replaced(m: Cell) -> Tensor:
    m.w = m.w * 3.0
    m.w = m.w * 1.0
    let z = ones([4]) * 7.0
    return ones([4])

let m = Cell()
m.w = m.w * 2.0
let s = snap(m)
m.w = m.w * 3.0
let z = ones([4]) * 7.0
print(s.t.sum().item())
print(kept(m, |k: int| put(m, k)).sum().item())
print(times(m, |k: int| replaced(m)).sum().item())
"#,
        "8\n24\n72",
    );
}

/// The stores of a serve endpoint count like any others.
#[cfg(feature = "experimental-cfie")]
#[test]
fn a_store_in_a_serve_endpoint_is_seen() {
    prints(
        r#"model M:
    w: Tensor = ones([4])

let m = M()

serve S:
    max_batch: 4

    @endpoint
    fn process(prompt: str) -> str:
        m.w = m.w * 2.0
        let old = m.w
        m.w = m.w * 3.0
        let z = ones([4]) * 7.0
        print(old.sum().item())

print("done")
"#,
        "8\ndone",
    );
}

/// A container built from a field read that takes no reference of its own,
/// and then gets somewhere the compiler does not follow: returned by the
/// function it was passed to, built by a function value, taken out of a
/// temporary, or copied by `zip` and `enumerate`. The field keeps its
/// reference to what it lent.
#[test]
fn a_tensor_lent_to_a_container_outlives_the_store() {
    prints(
        r#"model M:
    w: Tensor = ones([4])

fn ident(x: List<Tensor>) -> List<Tensor>:
    return x

fn as_list(t: Tensor) -> List<Tensor>:
    return [t]

fn first(xs: List<Tensor>) -> List<Tensor>:
    return [xs[0]]

fn main():
    let m = M()
    m.w = m.w * 2.0
    let wrap = |t: Tensor| [t]
    let fs = [as_list]
    let held: List<List<Tensor>> = []
    for xs in [[m.w]]:
        held.append(xs)
    match [m.w]:
        case ys:
            held.append(ys)
    let a = ident([m.w])
    let b = wrap(m.w)
    let c = fs[0](m.w)
    let d = first([m.w])
    let e = [m.w][0]
    let f = [m.w, m.w][0:1]
    let g = {"a": [m.w]}["a"]
    let h = zip([m.w], [1])
    let pairs: List<(Tensor, int)> = []
    for pair in zip([m.w], [1]):
        pairs.append(pair)
    let i = enumerate([m.w])
    let j = if true:
        [m.w]
    else:
        [ones([4])]
    m.w = m.w * 3.0
    let other = ones([4]) * 100.0
    print(held[0][0].sum().item() + held[1][0].sum().item())
    print(a[0].sum().item() + b[0].sum().item() + c[0].sum().item() + d[0].sum().item())
    print(e.sum().item() + f[0].sum().item() + g[0].sum().item())
    print(h[0])
    print(i[0])
    print(pairs[0])
    print(j[0].sum().item())

    let n = M()
    let named = ones([4]) * 5.0
    n.w = named
    named = zeros([4])
    let k = wrap(n.w)
    n.w = n.w * 3.0
    let after = ones([4]) * 100.0
    print(k[0].sum().item())

main()
"#,
        "16\n32\n24\n(tensor([2.0, 2.0, 2.0, 2.0]), 1)\n(0, tensor([2.0, 2.0, 2.0, 2.0]))\n\
         (tensor([2.0, 2.0, 2.0, 2.0]), 1)\n8\n20",
    );
}

/// A list literal that is only read where it is written, or handed down to
/// functions that only take elements out of it, and a container nothing
/// reads, lend nothing: the tensors are freed by the next store as before.
#[test]
#[cfg(target_os = "linux")]
fn a_list_that_is_only_read_lets_the_field_free() {
    runs_in_150_mb(
        r#"model M:
    a: Tensor = ones([512, 512])
    b: Tensor = ones([512, 512])

fn total(ps: List<Tensor>) -> float:
    let s = 0.0
    for p in ps:
        s = s + p.sum().item()
    return s + ps[0].sum().item() * 0.0 + float(len(ps))

fn through(ps: List<Tensor>, again: int) -> float:
    if again > 0:
        return through(ps, again - 1)
    return total(ps)

struct Box:
    t: Tensor

fn main():
    let m = M()
    let s = 0.0
    for i in range(300):
        for p in [m.a, m.b]:
            s = s + p.sum().item()
        for (p, k) in zip([m.a, m.b], [1, 2]):
            s = s + p.sum().item()
        for (k, p) in enumerate([m.a, m.b]):
            s = s + p.sum().item()
        for p in reversed([m.a, m.b]):
            s = s + p.sum().item()
        s = s + through([m.a, m.b], 1)
        let unread = [m.a]
        let boxed = Box(t=m.b)
        m.a = m.a * 1.0
        m.b = m.b * 1.0
    print(s)
    print("done")

main()
"#,
    );
}

/// A model field initialized from another field, or from an element of a
/// list, holds what it took after the source is stored into, also when the
/// store happens in the initializer itself.
#[test]
fn a_field_initialized_from_a_field_outlives_the_store() {
    prints(
        r#"model M:
    w: Tensor = ones([4])

struct Box:
    t: Tensor

fn bump(m: M) -> Tensor:
    m.w = m.w * 3.0
    let z = ones([4]) * 7.0
    return ones([4])

model FromModel(src: M):
    c: Tensor = src.w

model FromStruct(src: Box):
    c: Tensor = src.t

model FromList(ws: List<Tensor>):
    c: Tensor = ws[0]

model Product(src: M):
    c: Tensor = src.w * bump(src)

fn main():
    let m = M()
    m.w = m.w * 2.0
    let a = FromModel(m)
    let b = Box(t=ones([4]))
    b.t = b.t * 2.0
    let c = FromStruct(b)
    let d = FromList([m.w])
    m.w = m.w * 3.0
    b.t = b.t * 3.0
    let z = ones([4]) * 7.0
    print(a.c.sum().item())
    print(c.c.sum().item())
    print(d.c.sum().item())
    let n = M()
    n.w = n.w * 2.0
    let e = Product(n)
    print(e.c.sum().item())

main()
"#,
        "8\n8\n8\n8",
    );
}

/// Storing back the tensor the field already holds, as `.contiguous()`, `.to()`
/// with its own dtype and a function returning its argument do, keeps one
/// reference: the next computed store frees it.
#[test]
#[cfg(target_os = "linux")]
fn storing_a_field_s_own_tensor_back_keeps_one_reference() {
    runs_in_150_mb(
        r#"fn same(t: Tensor) -> Tensor:
    return t

model M:
    a: Tensor = ones([512, 512])
    b: Tensor = ones([512, 512])
    c: Tensor = ones([512, 512])

fn main():
    let m = M()
    for i in range(300):
        m.a = m.a * 1.0
        m.a = m.a.contiguous()
        m.b = m.b * 1.0
        m.b = m.b.to(f32)
        m.c = m.c * 1.0
        m.c = same(m.c)
    print((m.a + m.b + m.c).sum().item())
    print("done")

main()
"#,
    );
}

/// A local list of tensors read from fields gives its references up with
/// itself, so the tensors a field replaces are still freed.
#[test]
#[cfg(target_os = "linux")]
fn a_local_list_of_fields_releases_its_references() {
    runs_in_150_mb(
        r#"model M:
    w: Tensor = ones([512, 512])

fn norm(m: M) -> float:
    let xs = [m.w]
    let t = 0.0
    for p in xs:
        t = t + p.sum().item()
    return t

fn main():
    let m = M()
    let s = 0.0
    for i in range(300):
        let xs = [m.w]
        s = s + xs[0].sum().item() + norm(m)
        let n = m.w * 1.0
        m.w = n
    print(s)
    print("done")

main()
"#,
    );
}

/// The list's reference keeps the tensor while the list is alive.
#[test]
fn a_local_list_of_fields_keeps_what_the_field_replaced() {
    prints(
        r#"model M:
    w: Tensor = ones([4])

fn main():
    let m = M()
    for i in range(3):
        let xs = [m.w]
        m.w = m.w * 2.0
        let n = m.w * 1.0
        m.w = n
        let other = ones([4]) * 100.0
        print(xs[0].sum().item() + other.sum().item() * 0.0)

main()
"#,
        "4\n8\n16",
    );
}

/// A container that borrows from a name relies on the name's reference, so
/// storing that name's tensor in a field still releases what it replaces.
#[test]
#[cfg(target_os = "linux")]
fn a_container_of_a_name_lets_the_field_free() {
    runs_in_150_mb(
        r#"model M:
    w: Tensor = ones([512, 512])

struct Box:
    t: Tensor

fn first(xs: List<Tensor>) -> float:
    return xs[0].sum().item()

fn keeps_the_list(xs: List<Tensor>) -> float:
    let ys = xs
    return ys[0].sum().item()

fn main():
    let m = M()
    let s = 0.0
    for i in range(300):
        let g = m.w * 0.999
        let xs = [g]
        let d = {"g": g}
        let b = Box(t=g)
        s = s + keeps_the_list([g]) + xs[0].sum().item() + d["g"].sum().item() + b.t.sum().item()
        m.w = g
        let w = m.w
        let ys = [w]
        let e = Box(t=w)
        s = s + first([w]) + ys[0].sum().item() + e.t.sum().item()
        m.w = w * 0.999
    print(s)
    print("done")

main()
"#,
    );
}

/// What a container borrowed from a name stays readable after the name's
/// tensor has been in a field and left it.
#[test]
fn a_tensor_lent_before_and_after_it_is_stored_is_kept() {
    prints(
        r#"model M:
    w: Tensor = ones([4])

let m = M()
let keep: List<List<(Tensor, int)>> = []
let early: List<List<(Tensor, int)>> = []
for i in range(1):
    let y = m.w * 2.0
    early.append(zip([y], [1]))
    m.w = y
    keep.append(zip([m.w], [2]))
    let late = m.w
    keep.append(zip([late], [3]))
m.w = m.w * 3.0
let z = ones([4]) * 7.0
print(keep[0][0])
print(keep[1][0])
print(m.w.sum().item() + z.sum().item() * 0.0)
"#,
        "(tensor([2.0, 2.0, 2.0, 2.0]), 2)\n(tensor([2.0, 2.0, 2.0, 2.0]), 3)\n24",
    );
}

/// A helper that only reads the tensors of the list or dict it is given, a
/// method included, lends nothing that lasts.
#[test]
#[cfg(target_os = "linux")]
fn a_helper_that_only_reads_lets_the_field_free() {
    runs_in_150_mb(
        r#"model M:
    w: Tensor = ones([512, 512])

    fn sq(self, ps: List<Tensor>) -> float:
        let t = 0.0
        for p in ps:
            t = t + (p * p).sum().item()
        return t

    fn step(self) -> int:
        let t = self.sq([self.w])
        self.w = self.w * 0.999
        return 0

fn parts(ps: List<Tensor>) -> float:
    let n = ps.len()
    let each = [p.sum().item() for p in ps]
    let t = 0.0
    for x in each:
        t = t + x
    return t

fn numbered(ps: List<Tensor>) -> float:
    let t = 0.0
    for (k, p) in enumerate(ps):
        t = t + p.sum().item()
    return t

fn main():
    let m = M()
    let s = 0.0
    for i in range(300):
        s = s + parts([m.w]) + numbered([m.w]) + m.sq([m.w])
        let a = m.step()
        save_safetensors({"w": m.w}, "w.safetensors")
    print(s)
    print("done")

main()
"#,
    );
}

/// What a callee hands on from the list it is given is kept, also through a
/// comprehension or `zip`.
#[test]
fn what_a_callee_takes_from_a_list_outlives_the_store() {
    prints(
        r#"model M:
    w: Tensor = ones([4])

struct Box:
    t: Tensor

fn boxed(ps: List<Tensor>) -> List<Box>:
    return [Box(t=p) for p in ps]

fn paired(ps: List<Tensor>) -> List<(Tensor, int)>:
    return zip(ps, [1])

fn main():
    let m = M()
    m.w = m.w * 2.0
    let a = boxed([m.w])
    let b = paired([m.w])
    m.w = m.w * 3.0
    let other = ones([4]) * 7.0
    print(a[0].t)
    print(b[0])

main()
"#,
        "tensor([2.0, 2.0, 2.0, 2.0])\n(tensor([2.0, 2.0, 2.0, 2.0]), 1)",
    );
}

/// An element taken from a local list of names outlives the name's next
/// binding.
#[test]
fn an_element_of_a_list_of_names_outlives_a_rebinding() {
    prints(
        r#"model M:
    w: Tensor = ones([4])

fn main():
    let m = M()
    m.w = m.w * 2.0
    for i in range(1):
        let w = m.w
        let xs = [w]
        let a = xs[0]
        w = zeros([4])
        m.w = m.w * 3.0
        let other = ones([4]) * 7.0
        print(a)
        print(w.sum().item() + other.sum().item() * 0.0)
    for i in range(1):
        let w = m.w
        for p in [w]:
            w = zeros([4])
            m.w = m.w * 3.0
            let other = ones([4]) * 7.0
            print(p)
            print(other.sum().item() * 0.0)

main()
"#,
        "tensor([2.0, 2.0, 2.0, 2.0])\n0\ntensor([6.0, 6.0, 6.0, 6.0])\n0",
    );
}

/// A call written like one to a function that only reads its list may run
/// something that keeps it: a function held by a struct or a dict under the
/// name of a model method, a parameter or a nested function of that name.
#[test]
fn a_callee_of_the_same_name_as_a_reading_function_keeps_the_tensor() {
    prints_with_library(
        r#"fn apply(total: (List<Tensor>) -> List<Tensor>, ps: List<Tensor>) -> List<Tensor>:
    return total(ps)
"#,
        r#"from lib import apply

model M:
    w: Tensor = ones([4])

model R:
    fn keep(self, ps: List<Tensor>) -> int:
        return len(ps)

struct S:
    keep: (List<Tensor>) -> List<Tensor>

fn total(ps: List<Tensor>) -> int:
    return len(ps)

fn same(ps: List<Tensor>) -> List<Tensor>:
    return ps

fn through(s: S, m: M) -> List<Tensor>:
    return s.keep([m.w])

fn by_parameter(m: M) -> List<Tensor>:
    fn inner(total: (List<Tensor>) -> List<Tensor>, m: M) -> List<Tensor>:
        return total([m.w])
    return inner(same, m)

fn by_name(m: M) -> List<Tensor>:
    fn total(ps: List<Tensor>) -> List<Tensor>:
        return ps
    return total([m.w])

let m = M()
m.w = m.w * 2.0
let s = S(keep = same)
let d = {"keep": same}
let a = s.keep([m.w])
let b = d.keep([m.w])
let c = through(s, m)
let e = by_parameter(m)
let f = by_name(m)
let g = apply(same, [m.w])
m.w = m.w * 3.0
let z = ones([4]) * 7.0
print(a)
print(b)
print(c)
print(e)
print(f)
print(g)
"#,
        &["[tensor([2.0, 2.0, 2.0, 2.0])]"; 6].join("\n"),
    );
}

/// A comprehension goes over a list literal as a `for` does, and a struct
/// built to be read by a function keeps nothing: neither lends the field's
/// tensor for good.
#[test]
#[cfg(target_os = "linux")]
fn a_comprehension_and_a_struct_argument_let_the_field_free() {
    runs_in_150_mb(
        r#"model M:
    w: Tensor = ones([512, 512])
    b: Tensor = ones([512, 512])

struct Pair:
    a: Tensor
    b: Tensor

fn total(p: Pair) -> float:
    return p.a.sum().item() + p.b.sum().item()

fn main():
    let m = M()
    let s = 0.0
    for i in range(150):
        let each = [p.sum().item() for p in [m.w, m.b]]
        let both = [(p * g).sum().item() for (p, g) in zip([m.w, m.b], [1.0, 2.0])]
        s = s + each[0] + both[1] + total(Pair(a = m.w, b = m.b))
        m.w = m.w * 0.999
        m.b = m.b * 0.999
    print("done")

main()
"#,
    );
}

#[test]
fn what_a_comprehension_or_a_reader_of_a_struct_keeps_outlives_the_store() {
    prints(
        r#"model M:
    w: Tensor = ones([4])

struct Pair:
    a: Tensor
    n: int

fn field(p: Pair) -> Tensor:
    return p.a

fn wrapped(p: Pair) -> List<Tensor>:
    return [p.a]

let m = M()
m.w = m.w * 2.0
let each = [p for p in [m.w]]
let pairs = [(p, q) for (p, q) in zip([m.w], [m.w])]
let got = field(Pair(a = m.w, n = 0))
let held = wrapped(Pair(a = m.w, n = 0))
m.w = m.w * 3.0
let z = ones([4]) * 7.0
print(each)
print(pairs[0])
print(got)
print(held)
"#,
        "[tensor([2.0, 2.0, 2.0, 2.0])]\n\
         (tensor([2.0, 2.0, 2.0, 2.0]), tensor([2.0, 2.0, 2.0, 2.0]))\n\
         tensor([2.0, 2.0, 2.0, 2.0])\n\
         [tensor([2.0, 2.0, 2.0, 2.0])]",
    );
}

/// A function or method of an imported module that only reads its list, also
/// through `reversed` in a comprehension and through another method of `self`,
/// keeps nothing of it.
#[test]
#[cfg(target_os = "linux")]
fn an_imported_reader_of_a_list_lets_the_field_free() {
    runs_in_150_mb_with_library(
        r#"fn backwards(ps: List<Tensor>) -> float:
    let n = [p.sum().item() for p in reversed(ps)]
    return n[0]

model Norm:
    k: Tensor = ones([1])

    fn total(self, ps: List<Tensor>) -> float:
        return ps[0].sum().item()

    fn twice(self, ps: List<Tensor>) -> float:
        return self.total(ps) * 2.0
"#,
        r#"from lib import backwards, Norm

model M:
    w: Tensor = ones([512, 512])
    b: Tensor = ones([512, 512])

fn main():
    let m = M()
    let h = Norm()
    let s = 0.0
    for i in range(300):
        s = s + backwards([m.w]) + h.twice([m.b])
        m.w = m.w * 0.999
        m.b = m.b * 0.999
    print("done")

main()
"#,
    );
}

/// A variable or parameter in one body says nothing about what a call of the
/// same name runs in another.
#[test]
#[cfg(target_os = "linux")]
fn a_name_bound_elsewhere_does_not_hide_a_reading_function() {
    runs_in_150_mb(
        r#"model M:
    w: Tensor = ones([512, 512])

fn total(ps: List<Tensor>) -> float:
    return ps[0].sum().item()

fn other(total: float) -> float:
    let x = total
    return x

fn main():
    let m = M()
    let s = 0.0
    for i in range(300):
        s = s + other(total([m.w]))
        m.w = m.w * 0.999
    print("done")

main()
"#,
    );
}
