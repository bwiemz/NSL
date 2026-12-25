//! Every `tensor.to(..)` result is one reference of its own.
//!
//! A cast to the dtype the tensor already had returned the tensor without
//! counting it, while the program treated the result as a second value: the
//! first of the two to be released freed it under the other. It printed
//! whatever was allocated next, or died with `invalid tensor handle`. Casts
//! that did convert stayed allocated in several positions.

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
        // glibc fills freed blocks, so a read of one shows.
        .env("MALLOC_PERTURB_", "165")
        .output()
        .unwrap()
}

fn stdout_of(source: &str, args: &[&str]) -> String {
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), source, args);
    assert!(
        out.status.success(),
        "{args:?}: {}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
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

fn row(value: &str) -> String {
    format!("tensor([{value}, {value}, {value}, {value}])\n")
}

/// A cast to the dtype the source already has, held while the source (or the
/// result) goes away and another tensor is allocated.
#[test]
fn a_same_dtype_cast_outlives_its_source_and_the_other_way_round() {
    // `D` is the dtype under test and `S` an f32 source converted to it, so
    // that the cast of `s` below is a same-dtype one for both.
    let program = r#"struct Box:
    t: Tensor
model M:
    w: Tensor = full([4], 1.5).to(D)
    fn get(self) -> Tensor:
        return self.w.to(D)
fn named(t: Tensor) -> Tensor:
    let u = t.to(D)
    return u
fn local(t: Tensor):
    let a = t.to(D)
    a = t.to(D)
    t.to(D)
    print(a)

let s = full([4], 1.5).to(D)

# A temporary, and a name for one.
let a = full([4], 2.5).to(D)
let b = full([4], 7.0)
print(a)

# The source is rebound, then the result.
let src = s * 1.0
let kept = src.to(D)
src = s * 3.0
let dst = src.to(D)
dst = s * 5.0
let c = full([4], 7.0)
print(kept)
print(src)

# A loop reassigns a name to a cast of itself.
let x = s * 1.0
for i in 0..3:
    x = x.to(D)
    let y = x.to(D)
    print(y)
print(x)

# Containers.
let base = s * 1.0
let list = [base.to(D)]
let pair = {"k": base.to(D)}
let boxed = Box(t=base.to(D))
base = s * 3.0
let d = full([4], 7.0)
print(list[0])
print(pair["k"])
print(boxed.t)

# Functions, a parameter's locals, a model field.
print(named(s))
local(s)
let m = M()
let w = m.get()
m.w = m.w.to(D)
print(m.get())
m.w = s * 3.0
let e = full([4], 7.0)
print(w)
print(s)
"#;
    let values = [
        "2.5", "1.5", "4.5", "1.5", "1.5", "1.5", "1.5", "1.5", "1.5", "1.5", "1.5", "1.5",
        "1.5", "1.5", "1.5",
    ];
    let expected: String = values.iter().map(|v| row(v)).collect();
    for dtype in ["f32", "f64"] {
        assert_eq!(stdout_of(&program.replace("(D)", &format!("({dtype})")), &["run"]), expected, "{dtype}");
    }
}

/// Views and temporaries of every layout: the cast of each, and of a chain.
#[test]
fn casts_of_views_hold_the_values_after_the_source_is_gone() {
    let program = r#"let b = arange(0.0, 6.0)
let v = b.reshape([2, 3]).to(D)
let t = b.reshape([2, 3]).transpose(0, 1).to(D)
let e = full([1, 3], 2.0).expand([2, 3]).to(D)
let sl = b.slice(0, 1, 4).to(D)
let chain = b.to(D).to(D).to(D)
let back = b.to(D).to(f32).to(D)
b = full([6], 7.0)
let z = full([6], 9.0)
print(v)
print(t)
print(e)
print(sl)
print(chain)
print(back)
"#;
    let all = "tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])\n";
    let expected = format!(
        "tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])\n\
         tensor([[0.0, 3.0], [1.0, 4.0], [2.0, 5.0]])\n\
         tensor([[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]])\n\
         tensor([1.0, 2.0, 3.0])\n{all}{all}"
    );
    for dtype in ["f32", "f64"] {
        assert_eq!(stdout_of(&program.replace("(D)", &format!("({dtype})")), &["run"]), expected, "{dtype}");
    }
}

/// 1 MB tensors, 200 rounds. Each position casts a tensor made in that round,
/// so a reference that is not released strands 200 MB, whether the cast copied
/// (`f64`) or handed the source back (`f32`).
#[test]
#[cfg(target_os = "linux")]
fn every_cast_result_is_released() {
    for dtype in ["f32", "f64", "cpu"] {
        for body in [
            // Unbound: printed, formatted, discarded, a receiver, a chain.
            "    print(full([262144], 1.0).to(D).sum())\n",
            "    let line = f\"{full([262144], 1.0).to(D).sum()}\"\n",
            "    full([262144], 1.0).to(D)\n",
            "    print(full([262144], 1.0).to(D).to(D).to(D).sum())\n",
            // Bound, and bound then rebound.
            "    let a = full([262144], 1.0).to(D)\n",
            "    let a = full([262144], 1.0).to(D)\n    a = a.to(D)\n",
            // An argument: read, handed back, stored and dropped.
            "    print(total(full([262144], 1.0).to(D)))\n",
            "    let a = same(full([262144], 1.0).to(D))\n",
            "    print(same(full([262144], 1.0).to(D)).sum())\n",
            // A return: of the cast, of a name for it, of a parameter's cast.
            "    let a = made()\n",
            "    let a = named(full([262144], 1.0))\n",
            "    let a = cast(full([262144], 1.0))\n",
            // An element of a list that only the call reads.
            "    print(stack([full([262144], 1.0).to(D), full([262144], 2.0).to(D)], 0).sum())\n",
            "    print(tensor_cat([full([262144], 1.0).to(D), full([262144], 2.0).to(D)], 0).sum())\n",
            // Either arm of a conditional expression.
            "    let a = full([262144], 1.0).to(D) if i > 100 else full([262144], 2.0).to(D)\n",
        ] {
            let program = format!(
                r#"fn total(t: Tensor) -> f64:
    return t.sum().item()
fn same(t: Tensor) -> Tensor:
    return t
fn cast(t: Tensor) -> Tensor:
    return t.to(D)
fn made() -> Tensor:
    return full([262144], 1.0).to(D)
fn named(t: Tensor) -> Tensor:
    let u = t.to(D)
    return u
for i in range(200):
{body}print("done")
"#
            )
            .replace("(D)", &format!("({dtype})"));
            runs_in_150_mb(&program);
        }
    }
}

/// A train block sweeps the step's names and a grad block releases its
/// temporaries: a cast that shared its source's reference freed a parameter or
/// an input there. The values must be those of the same program with no cast.
#[test]
fn casts_in_grad_and_train_blocks_change_nothing() {
    let train = r#"model Net:
    w: Tensor = ones([4, 4]) * 0.5

    fn forward(self, x: Tensor) -> Tensor:
        let a = xC
        let b = a
        let w = self.wC
        let y = b @ w
        let z = yCC
        a = z * 0.5
        return aC + z

fn loss_of(o: Tensor) -> Tensor:
    return mean(oC * oC)

let m = Net()
let x = ones([4, 4]) * 0.25

train(model = m, epochs = 4):
    optimizer: Adam(lr = 0.01)
    step(batch):
        let out = m.forward(x)
        let loss = loss_of(outC)
    callbacks:
        on_epoch(epoch, loss):
            print(loss)

print(sum(m.w))
print(x)
"#;
    let grad = r#"let w = full([2, 2], 1.5)
let x = full([2, 2], 2.0)
for i in 0..3:
    let (l, g) = grad(w):
        let a = wC
        let b = aC
        let p = (xC @ b)C
        sum(p * a)
    print(l)
    print(g)
print(w)
print(x)
"#;
    for program in [train, grad] {
        let plain = stdout_of(&program.replace('C', ""), &["run"]);
        for flags in [&["run"][..], &["run", "--source-ad"][..]] {
            // The same dtype records nothing on the tape and hands the source
            // back; `f64` and back records two casts.
            for cast in [".to(f32)", ".to(f64).to(f32)"] {
                let out = stdout_of(&program.replace('C', cast), flags);
                assert_eq!(out, plain, "{flags:?} {cast}");
            }
        }
    }
}

/// A packed (user-defined) dtype: to it, from it, and to the dtype the tensor
/// already has. A source that is not dense f32 or f64 used to be read as if it
/// were.
#[test]
fn packed_dtype_casts_are_references_of_their_own() {
    let program = r#"datatype Half:
    bits: 8
    @pack(value: f32) -> uint8:
        if value > 0.5:
            return 1
        else:
            return 0
    @unpack(packed: uint8) -> f32:
        if packed == 1:
            return 1.0
        else:
            return 0.0

let x = zeros([2, 2])
x[0, 1] = 1.0
let h = x.to(Half)
let same = h.to(Half)
let back = h.to(f32)
h = full([2, 2], 1.0).to(Half)
let other = full([2, 2], 7.0)
print(back)
print(same.to(f32))
for i in 0..3:
    print(same.to(Half).to(f64))
print(x.transpose(0, 1).to(Half).to(f32))
print(x.to(fp16).to(Half).to(f32))
print(x.to(bf16).to(Half).to(f32))
"#;
    let upright = "tensor([[0.0, 1.0], [0.0, 0.0]])\n";
    let turned = "tensor([[0.0, 0.0], [1.0, 0.0]])\n";
    let expected = format!("{}{turned}{upright}{upright}", upright.repeat(5));
    assert_eq!(stdout_of(program, &["run"]), expected);
}

/// A function value takes no reference of its own to what it keeps, so a cast
/// given to one, directly or through other functions, must not be released
/// with the statement.
#[test]
fn a_cast_kept_by_a_function_value_outlives_the_call() {
    let program = r#"fn wrap(t: Tensor) -> List<Tensor>:
    return [t]
fn relay(g: (Tensor) -> List<Tensor>, t: Tensor) -> List<Tensor>:
    return g(t)
fn recast(g: (Tensor) -> List<Tensor>, t: Tensor) -> List<Tensor>:
    return g(t.to(D))
fn first(fs: List<(Tensor) -> List<Tensor>>, t: Tensor) -> List<Tensor>:
    return fs[0](t)
fn local(t: Tensor) -> List<Tensor>:
    let g = wrap
    return g(t)
fn nested(t: Tensor) -> List<Tensor>:
    fn keep(u: Tensor) -> List<Tensor>:
        return [u]
    return keep(t)
fn gathered(g: (Tensor) -> List<Tensor>) -> List<Tensor>:
    let out: List<Tensor> = []
    for i in 0..3:
        let y = full([4], 1.0) * 1.5
        let r = g(y.to(D))
        out.append(r[0])
    return out
model M:
    k: Tensor = full([4], 0.0)
    fn run(self, g: (Tensor) -> List<Tensor>, t: Tensor) -> List<Tensor>:
        return g(t)

let s = full([4], 1.5)
let g = wrap
let same = |t| t
let listed = |t: Tensor| [t]
let m = M()

let a = g(s.to(D))
let b = relay(wrap, s.to(D))
let c = recast(wrap, s.to(D))
let d = first([wrap], s.to(D))
let e = local(s.to(D))
let f = nested(s.to(D))
let h = m.run(wrap, s.to(D))
let i = relay(wrap, s.to(f64).to(D))
let j = gathered(wrap)
let k = listed(s.to(f64))
let l: Tensor = same(s.to(f64))
let n = g((s * 1.0).to(f64))
let z = full([4], 9.0)
let y = full([4], 9.0).to(f64)
for kept in [a, b, c, d, e, f, h, i, j, k, n]:
    print(kept[0])
print(l)
"#;
    let expected = row("1.5").repeat(12);
    for dtype in ["f32", "f64"] {
        assert_eq!(stdout_of(&program.replace("(D)", &format!("({dtype})")), &["run"]), expected, "{dtype}");
    }
}

/// A function value that only reads a same-dtype cast leaves its receiver with
/// the references it had: counting another would strand one per round.
#[test]
#[cfg(target_os = "linux")]
fn a_same_dtype_cast_read_by_a_function_value_is_not_counted_again() {
    runs_in_150_mb(
        r#"fn total(t: Tensor) -> f64:
    return t.sum().item()
fn rounds(g: (Tensor) -> f64):
    for i in range(200):
        let x = full([262144], 1.0)
        print(g(x.to(f32)))
rounds(total)
print("done")
"#,
    );
}
