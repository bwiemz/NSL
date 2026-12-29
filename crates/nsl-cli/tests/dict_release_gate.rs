//! A dict releases a tensor it holds a reference of its own to when the value
//! is replaced or the dict is freed. It takes that reference only for a new
//! tensor, or for a name nothing else holds without one, and gives it up for
//! good once the value is read by name (`d.k`).
//!
//! Releasing too much is the worse failure, so most of this file is programs
//! that keep a value after its entry is replaced. They run with
//! `MALLOC_PERTURB_`, under which freed memory is overwritten at once, and the
//! runtime aborts on a tensor it has already freed.
//!
//! The memory tests run a built program under an address-space limit that it
//! can only meet when the values are released.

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

/// Tape AD and source AD, under which a dict releases nothing.
const BOTH_AD: [&[&str]; 2] = [&[], &["--source-ad"]];

/// Allocates and drops tensors, so that freed memory is handed out again
/// before it is read.
const CHURN: &str = r#"fn churn() -> float:
    let t = 0.0
    for i in range(20):
        let a = ones([4]) * 9.0
        t = t + a.sum().item()
    return t

"#;

/// Run `body` after `churn` and compare what it prints.
#[track_caller]
fn prints_after_churn(flags: &[&str], body: &str, expected: &str) {
    let dir = tempfile::tempdir().unwrap();
    let source = format!("{CHURN}{body}");
    let mut args = vec!["run"];
    args.extend(flags);
    let out = nsl(dir.path(), &source, &args);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{flags:?}: {:?}\n{stdout}\n{}\nprogram:\n{source}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(stdout.trim_end(), expected, "{flags:?} program:\n{source}");
}

#[test]
fn a_value_read_by_name_outlives_its_entry() {
    prints_after_churn(
        &[],
        r#"fn f() -> Tensor:
    let d = {"k": ones([2]) * 1.0}
    let a = d.k
    d["k"] = ones([2]) * 2.0
    let b = d.k
    d["k"] = ones([2]) * 3.0
    print(churn())
    print(a)
    print(b)
    print(d["k"])
    return d.k

fn g() -> float:
    let e = {"k": ones([2]) * 4.0}
    let kept = e.k
    e["k"] += ones([2])
    e["k"] += ones([2])
    print(churn())
    print(kept)
    print(e["k"])
    return 1.0

fn mixed() -> float:
    let d = {"k": ones([2]) * 7.0, "n": 3}
    let a: Tensor = d["k"]
    d["k"] = ones([2]) * 8.0
    print(churn())
    print(a)
    return 1.0

let r = f()
let z = g()
let y = mixed()
print(churn())
print(r)
"#,
        "720\ntensor([1.0, 1.0])\ntensor([2.0, 2.0])\ntensor([3.0, 3.0])\n\
         720\ntensor([4.0, 4.0])\ntensor([6.0, 6.0])\n720\ntensor([7.0, 7.0])\n\
         720\ntensor([3.0, 3.0])",
    );
}

#[test]
fn a_dict_parameter_and_a_second_name_keep_what_they_read() {
    for flags in BOTH_AD {
        prints_after_churn(
            flags,
            r#"fn update(d: Dict<str, Tensor<[2], f32, cpu> >) -> float:
    let v = d["k"]
    d["k"] = v * 2.0
    d["k"] = d["k"] + 1.0
    d["k"] += v
    print(churn())
    print(v)
    return d["k"].sum().item()

fn two_names() -> float:
    let d = {"k": ones([2]) * 4.0}
    let e = d
    let before = d["k"]
    e["k"] = before * 2.0
    d["k"] += ones([2])
    e["k"] *= 2.0
    d["k"] = d["k"]
    print(churn())
    print(before)
    print(e)
    for i in range(4):
        for name in e:
            e[name] = e[name] + 1.0
    print(churn())
    print(d["k"])
    return 1.0

let c = {"k": ones([2]) * 3.0}
let held = c.k
print(update(c))
print(update(c))
print(churn())
print(held)
let z = two_names()
"#,
            "720\ntensor([3.0, 3.0])\n20\n720\ntensor([10.0, 10.0])\n62\n720\n\
             tensor([3.0, 3.0])\n720\ntensor([4.0, 4.0])\n{\"k\": tensor([18.0, 18.0])}\n\
             720\ntensor([22.0, 22.0])",
        );
    }
}

/// A value put in from an element, a field, a parameter or a name something
/// else holds is not the dict's to release.
#[test]
fn a_value_something_else_holds_is_not_released() {
    prints_after_churn(
        &[],
        r#"model M:
    w: Tensor = ones([2]) * 5.0

fn lend(p, c: bool) -> Tensor:
    return p if c else p * 2.0

fn sources(x: Tensor) -> float:
    let m = M()
    let xs = [ones([2]) * 3.0]
    let y = ones([2]) * 7.0
    let alias = y
    let z = ones([2]) * 8.0
    let zs = []
    zs.append(z)
    let d = {"k": x}
    d["k"] = m.w
    d["k"] = xs[0]
    d["k"] = y
    d["k"] = z
    d["k"] = lend(x, true)
    d["k"] = ones([2])
    y = ones([2])
    z = ones([2])
    print(churn())
    print(x)
    print(m.w)
    print(xs[0])
    print(alias)
    print(zs[0])
    return 1.0

fn lent() -> float:
    let t = ones([2]) * 3.0
    let d = {"k": t}
    let y = lend(t, true)
    y = ones([2])
    print(churn())
    print(d["k"])
    return 1.0

let p = ones([2]) * 2.0
let a = sources(p)
print(p)
let b = lent()
"#,
        "720\ntensor([2.0, 2.0])\ntensor([5.0, 5.0])\ntensor([3.0, 3.0])\n\
         tensor([7.0, 7.0])\ntensor([8.0, 8.0])\ntensor([2.0, 2.0])\n720\ntensor([3.0, 3.0])",
    );
}

/// Names a dict does release, each read again after the entry and the name
/// have both let go of an earlier value.
#[test]
fn a_name_put_into_a_dict_keeps_its_own_reference() {
    let round = "720\ntensor([2.0, 2.0])\ntensor([2.0, 2.0])\n720\ntensor([2.0, 2.0])\n\
                 tensor([3.0, 3.0])\n";
    prints_after_churn(
        &[],
        r#"fn f() -> float:
    let d = {"k": zeros([2])}
    let e = {"k": zeros([2])}
    for i in range(3):
        let x = ones([2]) * 2.0
        d["k"] = x
        e["k"] = x
        d["k"] = ones([2])
        print(churn())
        print(e["k"])
        e["k"] = x * 2.0
        print(x)
        d["k"] = x
        x = ones([2]) * 3.0
        print(churn())
        print(d["k"])
        d["k"] = x
        d["k"] = x
        print(x)
    print(d["k"])
    return 1.0

let z = f()
"#,
        &format!("{}tensor([3.0, 3.0])", round.repeat(3)),
    );
}

#[test]
fn saved_and_loaded_values_survive_replacement() {
    prints_after_churn(
        &[],
        r#"fn f() -> float:
    let d = {"k": ones([2]) * 4.0, "m": ones([2]) * 6.0}
    save_safetensors(d, "state.safetensors")
    d["k"] = ones([2])
    d["m"] += ones([2])
    print(churn())
    let loaded = load_safetensors("state.safetensors")
    let kept = loaded["k"]
    let member = loaded.m
    loaded["k"] = ones([2]) * 3.0
    loaded["k"] += kept
    loaded["m"] = member * 2.0
    loaded["m"] += ones([2])
    print(churn())
    print(kept)
    print(member)
    print(loaded["k"])
    print(loaded["m"])
    print(d["m"])
    return 1.0

let z = f()
"#,
        "720\n720\ntensor([4.0, 4.0])\ntensor([6.0, 6.0])\ntensor([7.0, 7.0])\n\
         tensor([13.0, 13.0])\ntensor([7.0, 7.0])",
    );
}

/// A `@no_grad` function replaces an entry the tape has read, inside a `grad`
/// block. The release waits for the tape, and the gradient matches a finite
/// difference of the loss, which is linear in `w`.
#[test]
fn a_replacement_under_no_grad_inside_grad_keeps_the_gradient() {
    prints_after_churn(
        &[],
        r#"@no_grad
fn advance(d: Dict<str, Tensor<[2], f32, cpu> >) -> float:
    d["k"] = d["k"] * 3.0
    d["k"] += ones([2])
    print(churn())
    return 1.0

fn loss_at(w: Tensor, show: bool) -> float:
    let d = {"k": ones([2]) * 2.0}
    let (loss, g) = grad(w):
        let before = d["k"] * w
        advance(d)
        let after = d["k"] * w
        d["k"] = after * 1.0
        sum(before + after)
    print(churn())
    if show:
        print(g)
        print(d["k"])
    return loss.item()

let w = ones([2]) * 0.5
print(loss_at(w, true))
print((loss_at(w + 0.5, false) - loss_at(w - 0.5, false)) / 1.0)
"#,
        "720\n720\ntensor([9.0, 9.0])\ntensor([3.5, 3.5])\n9\n720\n720\n720\n720\n18",
    );
}

#[test]
fn a_returned_value_and_a_returned_dict_survive() {
    prints_after_churn(
        &[],
        r#"fn value() -> Tensor:
    let d = {"k": ones([2]) * 11.0}
    return d["k"]

fn member() -> Tensor:
    let d = {"k": ones([2]) * 12.0}
    return d.k

fn made() -> Dict<str, Tensor<[2], f32, cpu> >:
    let d = {"k": ones([2]) * 13.0}
    d["k"] = ones([2]) * 14.0
    return d

fn nested() -> float:
    let d = {"k": ones([2])}
    fn bump(e: Dict<str, Tensor<[2], f32, cpu> >) -> float:
        e["k"] = e["k"] * 3.0
        e["k"] += ones([2])
        return 1.0
    for i in range(3):
        bump(d)
    let taken = [d["k"] for i in range(2)]
    d["k"] = ones([2]) * 2.0
    print(churn())
    print(taken[1])
    return 1.0

let a = value()
let b = member()
let c = made()
let z = nested()
print(churn())
print(a)
print(b)
print(c)
"#,
        "720\ntensor([40.0, 40.0])\n720\ntensor([11.0, 11.0])\ntensor([12.0, 12.0])\n\
         {\"k\": tensor([14.0, 14.0])}",
    );
}

/// Build `source` and run it with 150 MB of address space. One thread and one
/// allocator arena keep the baseline far below that on any machine.
#[cfg(target_os = "linux")]
#[track_caller]
fn runs_in_150_mb(source: &str, expected: &str) {
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("prog");
    let out = nsl(dir.path(), source, &["build", "-o", program.to_str().unwrap()]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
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

/// A key-value cache grown by concatenation: every step replaces both entries.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_a_cache_replaced_in_a_loop() {
    runs_in_150_mb(
        r#"fn run(n: int) -> float:
    let cache = {"k": zeros([1, 0]), "v": zeros([1, 0])}
    for i in range(n):
        cache["k"] = tensor_cat([cache["k"], ones([1, 200])], 1)
        cache["v"] = tensor_cat([cache["v"], ones([1, 200])], 1)
    return sum(cache["k"]).item() + sum(cache["v"]).item()

print(run(600))
"#,
        "240000",
    );
}

/// The same from a function the dict is passed to, with a name as the value,
/// and with `+=`.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_values_replaced_through_a_parameter() {
    runs_in_150_mb(
        r#"fn step(d: Dict<str, Tensor<[65536], f32, cpu> >, x: Tensor<[65536], f32, cpu>) -> float:
    let y = x * 2.0
    d["k"] = y
    d["k"] += x
    d["j"] += x
    d["n"] = x * 3.0
    return 1.0

let x = ones([65536])
let d = {"k": ones([65536]), "j": zeros([65536]), "n": zeros([65536])}
for i in range(1000):
    step(d, x)
print(sum(d["k"]).item() + sum(d["j"]).item() / 1000.0 + sum(d["n"]).item())
"#,
        "458752",
    );
}

/// A dict freed at the end of each iteration takes its values with it.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_a_dict_made_in_a_loop() {
    runs_in_150_mb(
        r#"fn run(n: int) -> float:
    let total = 0.0
    for i in range(n):
        let y = ones([65536]) * 2.0
        let d = {"a": ones([65536]), "b": y}
        d["c"] = y * 2.0
        total = total + d["a"][0].item() + d["b"][0].item() + d["c"][0].item()
    return total

print(run(1000))
"#,
        "7000",
    );
}

/// In a `quant` block model a weight is a quantized handle typed as a tensor,
/// and `.clone()` of it is that handle again. A dict or list that replaces or
/// is freed with one leaves it, rather than read it as a tensor.
#[test]
fn a_quantized_weight_in_a_dict_or_a_list_is_left_alone() {
    prints_after_churn(
        &[],
        r#"model M:
    w: Tensor = ones([4, 4])

    fn weights(self) -> list<Tensor>:
        return [self.w.clone() for i in range(3)]

    fn copy_weight(self) -> Tensor:
        return self.w.clone()

    fn in_dict(self, x: Tensor) -> Tensor:
        let d = {"w": self.w.clone(), "v": self.copy_weight()}
        let y = x @ d["w"] + x @ d["v"]
        d["w"] = self.copy_weight()
        d["w"] = d["w"].to(cpu)
        let z = y + x @ d["w"]
        d["w"] = ones([4, 4])
        return z + d["w"]

    fn in_list(self, x: Tensor) -> Tensor:
        let ws = self.weights()
        let tail = ws[1:3]
        let y = x @ ws[0]
        for i in range(2):
            let t = ws[i]
            y = y + x @ t
        ws[0] = ones([4, 4])
        return y + ws[0] + x @ tail[1]

fn run_quantized():
    let m = M()
    quant static q from m:
        default: int8, per_tensor
    let x = ones([4, 4])
    for i in range(3):
        print(sum(q.in_dict(x)).item())
        print(sum(q.in_list(x)).item())

run_quantized()
"#,
        "208\n272\n208\n272\n208\n272",
    );
}
