//! A tensor read from a dict and used at once by `+ - * / @` or as the weight
//! of `embedding_lookup` is lent to the operator: one more reference to the
//! dict's own tensor, not a copy of it. A copy is still made where something
//! evaluated before the operator runs could write the tensor, where the stored
//! tensor is a strided view, and inside grad and train blocks.
//!
//! Lending too much changes what a program prints, so most of this file is
//! programs whose output depends on a copy or on a reference being kept. Each
//! runs on one thread and on four, with `MALLOC_PERTURB_`, under which freed
//! memory is overwritten at once.
//!
//! The memory tests run a built program under an address-space limit that it
//! can only meet when a read does not copy and every reference is given back.

use std::path::Path;
use std::process::Command;

fn nsl_build(dir: &Path, source: &str, flags: &[&str]) {
    std::fs::write(dir.join("program.nsl"), source).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .arg("build")
        .args(flags)
        .args(["program.nsl", "-o", "prog"])
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"))
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{flags:?}: {}\nprogram:\n{source}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Build `source` and compare what it prints on one thread and on four.
#[track_caller]
fn prints(flags: &[&str], source: &str, expected: &str) {
    let dir = tempfile::tempdir().unwrap();
    nsl_build(dir.path(), source, flags);
    for threads in ["1", "4"] {
        let out = Command::new(dir.path().join("prog"))
            .current_dir(dir.path())
            .env("NSL_CPU_THREADS", threads)
            .env("MALLOC_PERTURB_", "165")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
        assert!(
            out.status.success(),
            "{flags:?} {threads} threads: {:?}\n{stdout}\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(stdout.trim_end(), expected, "{flags:?} {threads} threads:\n{source}");
    }
}

/// Every right operand here writes the tensor the left one read, before the
/// operator runs, so the left one must be a copy.
#[test]
fn a_later_operand_that_writes_the_tensor_does_not_change_an_earlier_read() {
    prints(
        &[],
        r#"fn poke(x: Tensor) -> Tensor:
    x[0] = 100.0
    return ones([3])

fn poke_mm(x: Tensor) -> Tensor:
    x[0, 0] = 100.0
    return ones([2, 1])

fn poke_ids(x: Tensor) -> Tensor:
    x[0, 0] = 100.0
    return zeros([2])

fn bump(x: Tensor) -> int:
    x[0] = 100.0
    return 0

fn fresh(w: Dict<str, Tensor>) -> Tensor:
    let t = ones([3])
    w["c"] = t
    return t

fn run(w: Dict<str, Tensor>) -> int:
    let items = [ones([3])]
    let a = fresh(w)
    print(w["c"] + poke(a))
    print(w["c"])
    let b = fresh(w)
    print(w.c * poke(b))
    let c = fresh(w)
    print(w["c"] - (poke(c) * 2.0))
    let d = fresh(w)
    print(w["c"] + -poke(d))
    let e = fresh(w)
    print(w["c"] + items[bump(e)])
    let f = fresh(w)
    print(w["c"] + (poke(f) if true else ones([3])))
    let g = fresh(w)
    print(w["c"] + (g |> poke))
    let h = fresh(w)
    print((w["c"] + w["c"]) + poke(h))
    let i = fresh(w)
    print(w["c"] + (ones([3]) + poke(i)))
    let m = ones([2, 2])
    w["m"] = m
    print(w["m"] @ poke_mm(m))
    let j = fresh(w)
    print(poke(j) + w["c"])
    let emb = ones([2, 2])
    w["emb"] = emb
    print(embedding_lookup(w["emb"], poke_ids(emb)))
    return 0

let w: Dict<str, Tensor> = {"c": ones([3])}
let z = run(w)
"#,
        "tensor([2.0, 2.0, 2.0])\ntensor([100.0, 1.0, 1.0])\ntensor([1.0, 1.0, 1.0])\n\
         tensor([-1.0, -1.0, -1.0])\ntensor([0.0, 0.0, 0.0])\ntensor([2.0, 2.0, 2.0])\n\
         tensor([2.0, 2.0, 2.0])\ntensor([2.0, 2.0, 2.0])\ntensor([3.0, 3.0, 3.0])\n\
         tensor([3.0, 3.0, 3.0])\ntensor([[2.0], [2.0]])\ntensor([101.0, 2.0, 2.0])\n\
         tensor([[1.0, 1.0], [1.0, 1.0]])",
    );
}

/// A later operand replaces the entry, the same entry is read on both sides,
/// and writes through the entry and through a name bound to a read of it.
#[test]
fn a_lent_tensor_outlives_its_entry_and_stays_the_dicts_own() {
    prints(
        &[],
        r#"fn churn() -> float:
    let t = 0.0
    for i in range(20):
        let a = ones([3]) * 9.0
        t = t + a.sum().item()
    return t

fn swap(w: Dict<str, Tensor>) -> Tensor:
    w["b"] = zeros([3])
    let n = churn()
    return ones([3])

fn writes(w: Dict<str, Tensor>) -> int:
    w["a"] = ones([3])
    w["a"][0] = 100.0
    print(w["a"])
    let t = w["a"]
    t[1] = 50.0
    print(t)
    print(w["a"])
    w["a"] += w["a"]
    w["a"] *= 3.0
    print(w["a"] + w["a"])
    return 0

fn run(w: Dict<str, Tensor>) -> int:
    w["b"] = ones([3]) * 5.0
    let s = w["b"] + swap(w)
    print(churn())
    print(s)
    print(w["b"])
    w["b"] = ones([3]) * 5.0
    print(w["b"] * swap(w))
    let n = writes(w)
    return 0

fn same(w: Dict<str, Tensor>) -> Tensor:
    for i in range(2):
        print(w["a"] @ w["a"])
        print(w["a"] + w["a"])
        print(w["a"] * w["a"] - w["a"])
        print(w["a"] + 0.0)
        print(w["a"] * 1.0)
    let r = w["a"] @ w["a"] + w.a
    print(w["a"])
    w["a"] = zeros([2, 2])
    print(churn())
    return r

fn local_dict() -> Tensor:
    let d = {"k": ones([3]) * 2.0}
    return d["k"] * d["k"] + d.k

let w: Dict<str, Tensor> = {"b": ones([3])}
let z = run(w)
let q: Dict<str, Tensor> = {"a": arange(0.0, 4.0).reshape([2, 2])}
print(same(q))
print(q["a"])
for i in range(2):
    print(local_dict())
print(churn())
"#,
        "540\ntensor([6.0, 6.0, 6.0])\ntensor([0.0, 0.0, 0.0])\ntensor([5.0, 5.0, 5.0])\n\
         tensor([1.0, 1.0, 1.0])\ntensor([1.0, 50.0, 1.0])\ntensor([1.0, 1.0, 1.0])\n\
         tensor([12.0, 12.0, 12.0])\n\
         tensor([[2.0, 3.0], [6.0, 11.0]])\ntensor([[0.0, 2.0], [4.0, 6.0]])\n\
         tensor([[0.0, 0.0], [2.0, 6.0]])\ntensor([[0.0, 1.0], [2.0, 3.0]])\n\
         tensor([[0.0, 1.0], [2.0, 3.0]])\n\
         tensor([[2.0, 3.0], [6.0, 11.0]])\ntensor([[0.0, 2.0], [4.0, 6.0]])\n\
         tensor([[0.0, 0.0], [2.0, 6.0]])\ntensor([[0.0, 1.0], [2.0, 3.0]])\n\
         tensor([[0.0, 1.0], [2.0, 3.0]])\n\
         tensor([[0.0, 1.0], [2.0, 3.0]])\n540\ntensor([[2.0, 4.0], [8.0, 14.0]])\n\
         tensor([[0.0, 0.0], [0.0, 0.0]])\ntensor([6.0, 6.0, 6.0])\n\
         tensor([6.0, 6.0, 6.0])\n540",
    );
}

#[test]
fn a_strided_stored_view_is_read_through_a_copy() {
    prints(
        &[],
        r#"fn run(w: Dict<str, Tensor>, ids: Tensor) -> int:
    let x = ones([2, 1])
    print(w["t"] + 1.0)
    print(w["t"] @ x)
    print(w["t"] * w["t"])
    print(embedding_lookup(w["t"], ids))
    print(w["s"] + w["s"])
    print(w["s"] @ x)
    print(embedding_lookup(w["s"], ids))
    print(w["t"])
    print(w["s"])
    return 0

let m = arange(0.0, 6.0).reshape([2, 3])
let w: Dict<str, Tensor> = {"t": m.transpose(0, 1), "s": m[:, 1:3]}
let z = run(w, zeros([2]))
print(m)
"#,
        "tensor([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])\ntensor([[3.0], [5.0], [7.0]])\n\
         tensor([[0.0, 9.0], [1.0, 16.0], [4.0, 25.0]])\ntensor([[0.0, 3.0], [0.0, 3.0]])\n\
         tensor([[2.0, 4.0], [8.0, 10.0]])\ntensor([[3.0], [9.0]])\n\
         tensor([[1.0, 2.0], [1.0, 2.0]])\ntensor([[0.0, 3.0], [1.0, 4.0], [2.0, 5.0]])\n\
         tensor([[1.0, 2.0], [4.0, 5.0]])\ntensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])",
    );
}

/// `forward` is compiled with lending, and copies at run time while the tape
/// records.
#[test]
fn gradients_and_train_steps_through_dict_reads_are_unchanged() {
    for flags in [&[] as &[&str], &["--source-ad"]] {
        prints(
            flags,
            r#"fn forward(w: Dict<str, Tensor>, x: Tensor) -> Tensor:
    return (x @ w["w1"] + w["b1"]) * w["s"]

let w: Dict<str, Tensor> = {"w1": ones([3, 2]) * 0.5, "b1": ones([2]) * 0.25, "s": ones([2]) * 2.0}
let x = ones([2, 3])
for i in range(2):
    let (l, g) = grad(w["w1"]):
        sum(forward(w, x))
    print(l)
    print(g)
    let (l2, g2) = grad(w["s"]):
        sum(forward(w, x) + x @ w["w1"])
    print(g2)
    let (l3, g3) = grad(w.b1):
        sum(forward(w, x) * forward(w, x))
    print(g3)
    w["b1"] += g3 * -0.001
print(forward(w, x))

model M:
    a: Tensor = full([2], 5.0)

    fn forward(self, x: Tensor, frozen: Dict<str, Tensor>) -> Tensor:
        let d = {"w": self.a}
        return (x * d["w"]) * frozen["k"] + frozen["k"]

let m = M()
let y = full([2], 3.0)
let frozen: Dict<str, Tensor> = {"k": full([2], 2.0)}

train(model = m, epochs = 3):
    optimizer: SGD(lr = 0.01)
    step(batch):
        let loss = sum(m.forward(y, frozen))

print(m.a)
print(frozen["k"])
print(m.forward(y, frozen))
"#,
            "14.0\ntensor([[4.0, 4.0], [4.0, 4.0], [4.0, 4.0]])\ntensor([3.5, 3.5])\n\
             tensor([28.0, 28.0])\n13.776\ntensor([[4.0, 4.0], [4.0, 4.0], [4.0, 4.0]])\n\
             tensor([3.444, 3.444])\ntensor([27.552, 27.552])\n\
             tensor([[3.388896, 3.388896], [3.388896, 3.388896]])\ntensor([4.82, 4.82])\n\
             tensor([2.0, 2.0])\ntensor([30.920002, 30.920002])",
        );
    }
}

/// Run a built `source` under `limit` KB of address space.
#[cfg(target_os = "linux")]
#[track_caller]
fn runs_in(limit: u32, source: &str, expected: &str) {
    let dir = tempfile::tempdir().unwrap();
    nsl_build(dir.path(), source, &[]);
    let out = Command::new("sh")
        .arg("-c")
        .arg(format!("ulimit -v {limit}; exec ./prog"))
        .current_dir(dir.path())
        .env("MALLOC_ARENA_MAX", "1")
        .env("NSL_CPU_THREADS", "1")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{:?}: {}\nprogram:\n{source}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim_end(), expected, "{source}");
}

/// A reference kept past its statement would hold on to every replaced entry,
/// 800 MB in all.
#[test]
#[cfg(target_os = "linux")]
fn a_loop_of_lent_reads_gives_back_each_reference() {
    runs_in(
        150_000,
        r#"fn step(w: Dict<str, Tensor>, x: Tensor, ids: Tensor) -> float:
    w["m"] = ones([100, 100]) * 0.01
    w["e"] = ones([100, 100])
    let y = x @ w["m"] + x @ w["m"]
    let z = embedding_lookup(w["e"], ids)
    let s = w["m"] * w["e"] - w["m"]
    return y.sum().item() + z.sum().item() + s.sum().item()

fn run() -> float:
    let w: Dict<str, Tensor> = {"m": ones([1]), "e": ones([1])}
    let x = ones([1, 100])
    let ids = zeros([2])
    let total = 0.0
    for i in range(10000):
        total = total + step(w, x, ids)
    return total

print(run())
"#,
        "3999998.6267089844",
    );
}

/// Two 32 MB tensors and their sum, and a 64 MB weight: neither fits with a
/// copy of what is read.
#[test]
#[cfg(target_os = "linux")]
fn a_lent_read_takes_no_second_tensor() {
    runs_in(
        140_000,
        r#"fn added(w: Dict<str, Tensor>) -> float:
    let s = w["a"] + w["b"]
    return s.sum().item()

let w: Dict<str, Tensor> = {"a": ones([8000000]), "b": ones([8000000])}
print(added(w))
"#,
        "16000000",
    );
    runs_in(
        110_000,
        r#"fn looked_up(w: Dict<str, Tensor>) -> float:
    let ids = zeros([2])
    let e = embedding_lookup(w["c"], ids)
    return e.sum().item()

let w: Dict<str, Tensor> = {"c": ones([16000000, 1])}
print(looked_up(w))
"#,
        "2",
    );
}
