//! A struct, model, list or dict holds a tensor's handle. The tensor was
//! freed while the container still pointed to it: a later read printed
//! whatever had since been allocated there, or stopped with `invalid tensor
//! handle`. Every program here allocates again (`x * 7.0`) before it reads, so
//! a freed tensor shows as a wrong value.

use std::process::Command;

fn nsl(dir: &std::path::Path, src: &str, args: &[&str]) -> std::process::Output {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let prog = dir.join("case.nsl");
    std::fs::write(&prog, src).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .arg(&prog)
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl");
    assert!(out.status.success(), "{src}
{}", String::from_utf8_lossy(&out.stderr));
    out
}

/// Each case prints a `[4]` tensor filled with `value`, `lines` times.
fn check(cases: &[(&str, &str, f64, usize)]) {
    let mut wrong = Vec::new();
    for &(name, src, value, lines) in cases {
        let expected = format!("tensor([{value:?}, {value:?}, {value:?}, {value:?}])\n").repeat(lines);
        let dir = tempfile::tempdir().unwrap();
        let out = nsl(dir.path(), src, &["run"]);
        let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
        if stdout != expected {
            wrong.push(format!("{name}: {stdout:?}"));
        }
    }
    assert!(wrong.is_empty(), "freed while still held:\n{}", wrong.join("\n"));
}

/// The statement that computed the tensor used to free it on the way out.
#[test]
fn a_computed_tensor_moves_into_what_keeps_it() {
    check(&[
        ("struct_ctor", r#"struct Box:
    t: Tensor
let x = ones([4])
let s = Box(t=x * 2.0)
let z = x * 7.0
print(s.t)
"#, 2.0, 1),
        ("model_ctor", r#"model M(t: Tensor):
    w: Tensor = t
let x = ones([4])
let s = M(x * 2.0)
let z = x * 7.0
print(s.w)
"#, 2.0, 1),
        ("ctor_in_fn", r#"struct Box:
    t: Tensor
fn f(x: Tensor) -> Box:
    return Box(t=x * 2.0)
let x = ones([4])
let s = f(x)
let z = x * 7.0
print(s.t)
"#, 2.0, 1),
        ("fn_returns_struct", r#"struct Box:
    t: Tensor
fn wrap(p: Tensor) -> Box:
    return Box(t=p)
let x = ones([4])
let s = wrap(x * 2.0)
let z = x * 7.0
print(s.t)
"#, 2.0, 1),
        ("fn_returns_list", r#"fn wrap(p: Tensor) -> List<Tensor>:
    return [p]
let x = ones([4])
let s = wrap(x * 2.0)
let z = x * 7.0
print(s[0])
"#, 2.0, 1),
        ("fn_returns_local", r#"struct Box:
    t: Tensor
fn wrap(p: Tensor) -> Box:
    let b = Box(t=p)
    return b
let x = ones([4])
let s = wrap(x * 2.0)
let z = x * 7.0
print(s.t)
"#, 2.0, 1),
        ("method_returns_struct", r#"struct Box:
    t: Tensor
model M:
    w: Tensor = ones([4])
    fn wrap(self, p: Tensor) -> Box:
        return Box(t=p)
let x = ones([4])
let m = M()
let s = m.wrap(x * 2.0)
let z = x * 7.0
print(s.t)
"#, 2.0, 1),
        ("pipe", r#"struct Box:
    t: Tensor
fn wrap(p: Tensor) -> Box:
    return Box(t=p)
let x = ones([4])
let s = x * 2.0 |> wrap
let z = x * 7.0
print(s.t)
"#, 2.0, 1),
    ]);
}

/// The loop iteration that bound the name used to free the tensor.
#[test]
fn a_named_tensor_outlives_its_name_in_a_container() {
    check(&[
        ("append_list", r#"let x = ones([4])
let keep: List<List<Tensor>> = []
for i in 0..3:
    let w = x * float(i + 2)
    keep.append([w])
print(keep[0][0])
"#, 2.0, 1),
        ("append_struct", r#"struct Box:
    t: Tensor
let x = ones([4])
let keep: List<Box> = []
for i in 0..3:
    let w = x * float(i + 2)
    keep.append(Box(t=w))
print(keep[0].t)
"#, 2.0, 1),
        ("append_call", r#"struct Box:
    t: Tensor
fn wrap(p: Tensor) -> Box:
    return Box(t=p)
let x = ones([4])
let keep: List<Box> = []
for i in 0..3:
    let w = x * float(i + 2)
    keep.append(wrap(w))
print(keep[0].t)
"#, 2.0, 1),
        ("append_local", r#"struct Box:
    t: Tensor
let x = ones([4])
let keep: List<Box> = []
for i in 0..3:
    let w = x * float(i + 2)
    let b = Box(t=w)
    keep.append(b)
print(keep[0].t)
"#, 2.0, 1),
        ("assign_outer", r#"struct Box:
    t: Tensor
let x = ones([4])
let best = Box(t=x)
for i in 0..3:
    let w = x * float(i + 2)
    if i == 0:
        best = Box(t=w)
let z = x * 7.0
print(best.t)
"#, 2.0, 1),
        ("two_models", r#"struct Box:
    t: Tensor
model A:
    w: Tensor = ones([4])
    fn wrap(self, p: Tensor) -> Box:
        return Box(t=p)
model B:
    w: Tensor = ones([4])
    fn wrap(self, p: Tensor) -> Box:
        return Box(t=p)
let x = ones([4])
let a = A()
let keep: List<Box> = []
for i in 0..3:
    let w = x * float(i + 2)
    keep.append(a.wrap(w))
let z = x * 7.0
print(keep[0].t)
"#, 2.0, 1),
    ]);
}

#[test]
fn a_container_given_to_a_function_that_stores_it_keeps_its_tensor() {
    check(&[
        ("helper_appends", r#"struct Box:
    t: Tensor
fn add(l: List<Box>, b: Box):
    l.append(b)
let x = ones([4])
let keep: List<Box> = []
for i in 0..3:
    let w = x * float(i + 2)
    add(keep, Box(t=w))
let z = x * 7.0
print(keep[0].t)
"#, 2.0, 1),
        ("helper_appends_local", r#"struct Box:
    t: Tensor
fn add(l: List<Box>, b: Box):
    l.append(b)
let x = ones([4])
let keep: List<Box> = []
for i in 0..3:
    let w = x * float(i + 2)
    let b = Box(t=w)
    add(keep, b)
let z = x * 7.0
print(keep[0].t)
"#, 2.0, 1),
        ("helper_of_helper", r#"struct Box:
    t: Tensor
fn add(l: List<Box>, b: Box):
    l.append(b)
fn add2(l: List<Box>, b: Box):
    add(l, b)
let x = ones([4])
let keep: List<Box> = []
for i in 0..3:
    let w = x * float(i + 2)
    add2(keep, Box(t=w))
let z = x * 7.0
print(keep[0].t)
"#, 2.0, 1),
        ("helper_sets_field", r#"struct Box:
    t: Tensor
struct Holder:
    b: Box
fn put(h: Holder, b: Box):
    h.b = b
let x = ones([4])
let h = Holder(b=Box(t=x))
for i in 0..1:
    let w = x * float(i + 2)
    put(h, Box(t=w))
let z = x * 7.0
print(h.b.t)
"#, 2.0, 1),
        ("method_appends", r#"struct Box:
    t: Tensor
model M:
    w: Tensor = ones([4])
    fn add(self, l: List<Box>, b: Box):
        l.append(b)
let x = ones([4])
let m = M()
let keep: List<Box> = []
for i in 0..3:
    let w = x * float(i + 2)
    m.add(keep, Box(t=w))
let z = x * 7.0
print(keep[0].t)
"#, 2.0, 1),
    ]);
}

#[test]
fn rebinding_a_name_leaves_the_container_its_tensor() {
    check(&[
        ("rebind_list", r#"let x = ones([4])
let w = x * 2.0
let s = [w]
w = x * 3.0
let z = x * 7.0
print(s[0])
"#, 2.0, 1),
        ("rebind_dict", r#"let x = ones([4])
let w = x * 2.0
let s = {"a": w}
w = x * 3.0
let z = x * 7.0
print(s["a"])
"#, 2.0, 1),
        ("rebind_struct", r#"struct Box:
    t: Tensor
let x = ones([4])
let w = x * 2.0
let s = Box(t=w)
w = x * 3.0
let z = x * 7.0
print(s.t)
"#, 2.0, 1),
        ("rebind_model", r#"model M(t: Tensor):
    w: Tensor = t
let x = ones([4])
let w = x * 2.0
let s = M(w)
w = x * 3.0
let z = x * 7.0
print(s.w)
"#, 2.0, 1),
        ("rebind_call", r#"struct Box:
    t: Tensor
fn wrap(p: Tensor) -> Box:
    return Box(t=p)
let x = ones([4])
let w = x * 2.0
let s = wrap(w)
w = x * 3.0
let z = x * 7.0
print(s.t)
"#, 2.0, 1),
        ("rebind_in_loop", r#"let x = ones([4])
let w = x * 2.0
let s = [w]
for i in 0..3:
    print(s[0])
    w = x * float(i + 3)
"#, 2.0, 3),
    ]);
}

#[test]
fn a_field_keeps_the_tensor_stored_in_it() {
    check(&[
        ("field_in_loop", r#"struct Box:
    t: Tensor
let x = ones([4])
let b = Box(t=x)
for i in 0..1:
    let w = x * float(i + 2)
    b.t = w
let z = x * 7.0
print(b.t)
"#, 2.0, 1),
        ("field_then_rebind", r#"struct Box:
    t: Tensor
let x = ones([4])
let w = x * 2.0
let s = Box(t=zeros([4]))
s.t = w
w = x * 3.0
let z = x * 7.0
print(s.t)
"#, 2.0, 1),
        ("state_model", r#"model M:
    c: Tensor = zeros([4])
let m = M()
for i in 0..3:
    let n = m.c + 1.0
    m.c = n
let z = ones([4]) * 7.0
print(m.c)
"#, 3.0, 1),
        ("state_fn", r#"struct St:
    t: Tensor
fn step(s: St):
    let n = s.t + 1.0
    s.t = n
let s = St(t=zeros([4]))
for i in 0..3:
    step(s)
let z = ones([4]) * 7.0
print(s.t)
"#, 3.0, 1),
        ("state_method", r#"model M:
    c: Tensor = zeros([4])
    fn step(self, x: Tensor) -> Tensor:
        let n = self.c + x
        self.c = n
        return n
let m = M()
for i in 0..3:
    let y = m.step(ones([4]))
let z = ones([4]) * 7.0
print(m.c)
"#, 3.0, 1),
    ]);
}

/// `let old = b.t` used to share the field's reference: a function's cleanup
/// then freed the struct's own tensor, and a store to the field freed `old`.
#[test]
fn a_name_read_from_a_field_keeps_its_tensor() {
    check(&[
        ("struct_field_in_fn", r#"struct Box:
    t: Tensor
fn total(b: Box) -> float:
    let t = b.t
    return t.sum().item()
let x = ones([4])
let b = Box(t=x * 2.0)
let s = total(b) + total(b)
let z = x * 7.0
print(b.t)
"#, 2.0, 1),
        ("struct_field_in_parens", r#"struct Box:
    t: Tensor
fn total(b: Box) -> float:
    let t = (b.t)
    return t.sum().item()
let x = ones([4])
let b = Box(t=x * 2.0)
let s = total(b) + total(b)
let z = x * 7.0
print(b.t)
"#, 2.0, 1),
        ("struct_field_replaced", r#"struct Box:
    t: Tensor
let x = ones([4])
let b = Box(t=x)
let w = x * 2.0
b.t = w
w = x * 3.0
let old = b.t
b.t = w
let z = x * 7.0
print(old)
"#, 2.0, 1),
        ("model_field_replaced_in_method", r#"model Cell:
    h: Tensor = ones([4]) * 2.0
    fn swap(self, t: Tensor) -> Tensor:
        let old = self.h
        self.h = t
        return old
let x = ones([4])
let m = Cell()
for i in 0..4:
    let w = x * 2.0
    let old = m.swap(w)
    let z = x * 7.0
    print(old)
"#, 2.0, 4),
        ("model_field_replaced_by_a_callee", r#"model Cell:
    h: Tensor = ones([4]) * 2.0
    fn put(self, t: Tensor):
        self.h = t
let x = ones([4])
let m = Cell()
for i in 0..4:
    let w = x * 2.0
    let old = m.h
    m.put(w)
    let z = x * 7.0
    print(old)
"#, 2.0, 4),
        ("replaced_on_one_path", r#"struct Box:
    t: Tensor
let x = ones([4])
let b = Box(t=x * 2.0)
for i in 0..4:
    let w = x * 2.0
    let old = b.t
    if i % 2 == 0:
        b.t = w
    let z = x * 7.0
    print(old)
"#, 2.0, 4),
    ]);
}

/// Build `source` and run it with 150 MB of address space. One thread and one
/// allocator arena keep the baseline far below that on any machine.
#[cfg(target_os = "linux")]
fn runs_in_150_mb(source: &str) {
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("prog");
    nsl(dir.path(), source, &["build", "-o", program.to_str().unwrap()]);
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
        "{source}\n{:?}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

// Each loop below runs 300 times over 1 MB tensors, so one tensor kept per
// step is twice the limit.

/// A field updated every step releases what it held.
#[test]
#[cfg(target_os = "linux")]
fn a_field_updated_in_a_loop_releases_what_it_held() {
    runs_in_150_mb(
        r#"model M:
    c: Tensor = zeros([262144])
let m = M()
for i in 0..300:
    let n = m.c + 1.0
    m.c = n
print("done")
"#,
    );
}

/// A list built only to be read takes no reference, which nothing would give
/// back.
#[test]
#[cfg(target_os = "linux")]
fn a_list_passed_straight_to_a_reader_takes_no_reference() {
    runs_in_150_mb(
        r#"let x = ones([262144])
for i in 0..300:
    let a = x * 2.0
    let y = tensor_cat([a, x], 0)
print("done")
"#,
    );
    // Nor does one made after the name was rebound.
    runs_in_150_mb(
        r#"let h = zeros([262144])
for i in 0..300:
    h = h + 1.0
    let s = [h]
    let y = tensor_cat(s, 0)
print("done")
"#,
    );
}

/// The reference a name takes when it reads a field is given back each time
/// round the loop.
#[test]
#[cfg(target_os = "linux")]
fn a_name_read_from_a_field_in_a_loop_is_released() {
    runs_in_150_mb(
        r#"struct Box:
    t: Tensor
model M:
    c: Tensor = zeros([262144])
    fn step(self) -> float:
        let old = self.c
        let n = old + 1.0
        self.c = n
        return old.sum().item()
fn total(b: Box) -> float:
    let t = b.t
    return t.sum().item()
let m = M()
let x = ones([262144])
let b = Box(t=x)
let last = x
let s = 0.0
for i in 0..300:
    s += m.step()
    let old = m.c
    let n = old + 1.0
    m.c = n
    let w = x * 2.0
    let held = b.t
    b.t = w
    last = m.c
    s += held.sum().item() + total(b)
print("done")
"#,
    );
}
