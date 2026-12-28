//! A tensor read from a local or a field stays alive while the value read is in
//! use, though something in the same statement binds the local again or stores
//! into the field.
//!
//! The programs run with `MALLOC_PERTURB_`, under which freed memory is
//! overwritten at once, and the runtime aborts on a tensor it has already
//! freed.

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
        .env("MALLOC_PERTURB_", "165")
        .output()
        .unwrap()
}

/// Run `source` under tape AD and under source AD.
#[track_caller]
fn prints(source: &str, expected: &str) {
    for flags in [&[] as &[&str], &["--source-ad"]] {
        let dir = tempfile::tempdir().unwrap();
        let mut args = vec!["run"];
        args.extend(flags);
        let out = nsl(dir.path(), source, &args);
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

/// An argument read from a field that the callee stores into.
#[test]
fn a_field_passed_on_outlives_the_callees_store() {
    prints(
        r#"model M:
    w: Tensor = ones([4])

let m = M()

fn sgd(m: M, old: Tensor) -> float:
    let nw = old - ones([4]) * 0.25
    m.w = nw
    return (old - m.w).sum().item()

for step in range(3):
    print(sgd(m, m.w))
"#,
        "1\n1\n1",
    );
    prints(
        r#"model M:
    state: Tensor = ones([4])

    fn step(self, old: Tensor) -> float:
        self.state = old * 0.5
        let z = ones([4]) * 9.0
        return old.sum().item()

    fn run(self) -> float:
        let nw = self.state * 2.0
        self.state = nw
        nw = zeros([4])
        return self.step(self.state)

let m = M()
print(m.run())
"#,
        "8",
    );
}

/// An operand read from a field that a later operand's call stores into.
#[test]
fn a_field_operand_outlives_a_store_in_the_other_operand() {
    prints(
        r#"model M:
    w: Tensor = ones([4])

    fn bump(self) -> Tensor:
        let nw = self.w * 2.0
        self.w = nw
        return ones([4])

let m = M()
for i in range(3):
    let u = m.bump()
    print(m.w.sum().item())
    let y = m.w * m.bump()
    print(y.sum().item())
    print(m.w.sum().item())
"#,
        "8\n8\n16\n32\n32\n64\n128\n128\n256",
    );
}

/// A lambda's body is compiled as a `return` of its own.
#[test]
fn a_field_read_in_a_lambda_is_held() {
    prints(
        r#"model M:
    w: Tensor = ones([4])

    fn bump(self) -> Tensor:
        self.w = zeros([4])
        let z = ones([4]) * 100.0
        return ones([4])

fn step(m: M, old: Tensor) -> float:
    m.w = zeros([4])
    let z = ones([4]) * 9.0
    return old.sum().item()

let m = M()
let v = ones([4]) * 3.0
m.w = v
v = zeros([4])
let f = |i: int| (m.w + m.bump()).sum().item()
print(f(0))
let u = ones([4]) * 2.0
m.w = u
u = zeros([4])
let g = |i: int| step(m, m.w)
print(g(0))
"#,
        "16\n8",
    );
}

/// The store is in a `fn` declared inside another one.
#[test]
fn a_store_in_a_nested_function_counts() {
    prints(
        r#"model M:
    w: Tensor = ones([4])

fn outer(m: M):
    fn step(m: M, old: Tensor) -> float:
        let nw = old * 0.5
        m.w = nw
        nw = zeros([4])
        m.w = zeros([4])
        let z = ones([4]) * 9.0
        return old.sum().item()
    let a = ones([4]) * 8.0
    m.w = a
    a = zeros([4])
    print(step(m, m.w))

outer(M())
"#,
        "32",
    );
}

/// `for`, `match` and `while let` keep what they read while their bodies run.
#[test]
fn what_a_loop_or_match_read_outlives_a_store_in_its_body() {
    prints(
        r#"model M:
    a: Tensor = ones([4])
    b: Tensor = ones([4])

let m = M()
let v = ones([4]) * 2.0
m.a = v
v = zeros([4])
m.b = ones([4]) * 3.0
for w in [m.a, m.b]:
    m.a = zeros([4])
    let z = ones([4]) * 9.0
    print(w.sum().item())
"#,
        "8\n12",
    );
    prints(
        r#"model M:
    w: Tensor = ones([4])

fn main():
    let m = M()
    let nw = ones([4]) * 3.0
    m.w = nw
    nw = zeros([4])
    match m.w:
        case x:
            m.w = zeros([4])
            let z = ones([4]) * 100.0
            print(x.sum().item())
    let again = ones([4]) * 3.0
    m.w = again
    again = zeros([4])
    let i = 0
    while let x = m.w:
        m.w = ones([4]) * 5.0
        let z = ones([4]) * 100.0
        print(x.sum().item())
        i = i + 1
        if i > 2:
            break

main()
"#,
        "12\n12\n20\n20",
    );
}

#[test]
fn what_a_loop_or_match_read_outlives_the_name_being_bound_again() {
    prints(
        r#"fn main():
    let a = ones([4]) * 3.0
    match a:
        case x:
            a = ones([4]) * 5.0
            let z = ones([4]) * 100.0
            print(x.sum().item())
    print(a.sum().item())
    let b = ones([4]) * 2.0
    for v in [a, b]:
        a = zeros([4])
        b = zeros([4])
        let z = ones([4]) * 100.0
        print(v.sum().item())
    let c = ones([4]) * 3.0
    let i = 0
    while let x = c:
        c = ones([4]) * 5.0
        let z = ones([4]) * 100.0
        print(x.sum().item())
        i = i + 1
        if i > 1:
            break

main()
"#,
        "12\n20\n20\n8\n12\n20",
    );
}

/// The operand to the left of an `if` whose arm binds its name again.
#[test]
fn an_operand_outlives_a_rebind_in_an_if_arm() {
    prints(
        r#"fn main():
    let a = ones([4]) * 3.0
    let y = a + if true:
        a = ones([4]) * 5.0
        let z = ones([4]) * 100.0
        a * 1.0
    else:
        a * 1.0
    print(y)
    print(a)

main()
"#,
        "tensor([8.0, 8.0, 8.0, 8.0])\ntensor([5.0, 5.0, 5.0, 5.0])",
    );
}

/// The loss at the end of a `grad` block is compiled as a statement of its own.
#[test]
fn a_field_read_in_a_grad_loss_is_held() {
    prints(
        r#"model M:
    w: Tensor = ones([4])

    fn bump(self) -> Tensor:
        self.w = zeros([4])
        let z = ones([4]) * 100.0
        return ones([4])

fn main():
    let m = M()
    let v = ones([4]) * 3.0
    m.w = v
    v = zeros([4])
    let x = ones([4]) * 2.0
    let (loss, g) = grad(x):
        (x * (m.w + m.bump())).sum()
    print(loss.item())
    print(g)

main()
"#,
        "32\ntensor([4.0, 4.0, 4.0, 4.0])",
    );
}

/// Holds are given up on every way out of the code that took them: `return`,
/// `break`, `continue`, a condition, an `if` arm and a comprehension element.
#[test]
fn every_way_out_of_a_statement_is_compiled() {
    prints(
        r#"model M:
    w: Tensor = ones([4])

    fn swap(self, k: float) -> int:
        self.w = ones([4]) * k
        let z = ones([4]) * 100.0
        return 1

fn early(m: M, stop: int) -> float:
    for v in [m.w]:
        let ignored = m.swap(5.0)
        if stop == 1:
            return (v + m.w).sum().item()
        for u in [m.w, v]:
            let ignored2 = m.swap(6.0)
            if stop == 2:
                return (u + v).sum().item()
            if u.sum().item() > 0.0:
                continue
            break
        if stop == 3:
            break
    return 0.5

fn skip_and_stop(m: M) -> float:
    let total = 0.0
    let i = 0
    while i < 4:
        i = i + 1
        match m.w:
            case x:
                let ignored = m.swap(1.0 * i)
                total = total + x.sum().item()
                if i == 2:
                    continue
                if i == 3:
                    break
    return total

fn turns(m: M) -> float:
    let total = 0.0
    let i = 0
    while let x = m.w:
        i = i + 1
        let ignored = m.swap(10.0 * i)
        total = total + x.sum().item()
        if i == 1:
            continue
        if i == 3:
            break
    return total

fn always_leaves(m: M) -> float:
    while let x = m.w:
        let ignored = m.swap(2.0)
        return x.sum().item()
    return 0.0

fn conditions(m: M) -> int:
    let n = 0
    if (m.w + 0.0).sum().item() > 0.0 and m.swap(1.0) == 1:
        n = n + 1
    if m.w.sum().item() > 100.0 or (m.w * 1.0).sum().item() > 1.0:
        n = n + 1
    while (m.w * 1.0).sum().item() < 40.0:
        let ignored = m.swap(n * 10.0)
        n = n + 1
    let xs = [(m.w + 0.0).sum().item() for k in range(3) if m.w.sum().item() > 0.0 if m.swap(k + 1.0) == 1]
    print(xs)
    let ys = [(a + b).sum().item() for a in [m.w] for b in [m.w * 2.0, m.w] if m.swap(3.0) == 1]
    print(ys)
    assert(m.w.sum().item() > 0.0 and m.swap(7.0) == 1)
    return n

fn pick(m: M, c: bool) -> Tensor:
    return (m.w * 1.0 if c else m.w) + m.w * m.swap(4.0)

fn main():
    let m = M()
    for stop in range(4):
        let first = ones([4]) * 2.0
        m.w = first
        first = zeros([4])
        print(early(m, stop))
    let start = ones([4]) * 2.0
    m.w = start
    start = zeros([4])
    print(skip_and_stop(m))
    print(turns(m))
    print(always_leaves(m))
    let again = ones([4]) * 2.0
    m.w = again
    again = zeros([4])
    print(conditions(m))
    print(pick(m, true))
    print(pick(m, false))

main()
"#,
        "0.5\n28\n28\n0.5\n20\n132\n120\n[4, 8, 12]\n[36, 24]\n3\n\
         tensor([14.0, 14.0, 14.0, 14.0])\ntensor([8.0, 8.0, 8.0, 8.0])",
    );
}

/// The check of an attention launch ends the block it is in, partway through a
/// statement. A hold taken before it is still given up after it. (The launch
/// needs a GPU, so this reads the code instead of running it.)
#[test]
fn holds_are_given_up_after_an_attention_launch() {
    let source = r#"model M:
    k: Tensor = ones([1, 1, 4, 32])

    @flash_attention(head_dim=32, causal=false)
    fn forward(self, q: Tensor) -> Tensor:
        return self.k + scaled_dot_product_attention(q, self.k, self.k, 1.0)

    fn put(self, t: Tensor):
        let n = t * 1.0
        self.k = n

fn main():
    let m = M()
    print(m.forward(ones([1, 1, 4, 32])).sum())

main()
"#;
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("prog");
    let out = nsl(dir.path(), source, &["build", "--dump-ir", "-o", program.to_str().unwrap()]);
    let ir = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{ir}");
    let method = ir.split("IR: ").find(|part| part.contains("M_forward")).expect("the method's IR");
    // The three reads of `self.k`: each is retained, and freed again.
    let reads: Vec<&str> = method
        .lines()
        .filter(|line| line.contains("= load.i64") && line.ends_with(" v0"))
        .filter_map(|line| line.split_whitespace().next())
        .collect();
    assert_eq!(reads.len(), 3, "{method}");
    for read in reads {
        let alone = format!("({read})");
        let calls = method
            .lines()
            .filter(|line| line.trim_start().starts_with("call ") && line.ends_with(&alone))
            .count();
        assert_eq!(calls, 2, "the retain and the free of {read}:\n{method}");
    }
}

/// A hold not given up keeps a tensor of 4 MB each time round: 250 of them
/// cannot fit in 150 MB of address space.
#[cfg(target_os = "linux")]
#[test]
fn holds_are_given_up_each_time_round_a_loop() {
    let source = r#"model M:
    w: Tensor = ones([1000000])

    fn swap(self) -> int:
        let next = self.w * 1.0
        self.w = next
        return 0

fn first(m: M) -> float:
    for v in [m.w]:
        let ignored = m.swap()
        return v.sum().item()
    return 0.0

fn main():
    let m = M()
    let total = 0.0
    for i in range(250):
        match m.w:
            case x:
                let ignored = m.swap()
                total = total + first(m) + x.sum().item()
                continue
    print(total)
    let turns = 0
    while let x = m.w:
        let ignored = m.swap()
        turns = turns + 1
        if turns < 250:
            continue
        break
    print(turns)
    for i in range(250):
        match m.w:
            case x:
                let ignored = m.swap()
                if i == 249:
                    break
    let a = ones([1000000])
    for i in range(250):
        a = a + if true:
            a = a * 1.0
            a * 0.0
        else:
            a
    print(a.sum().item())
    let sums = [(m.w + 0.0 * m.swap()).sum().item() for i in range(250) if m.w.sum().item() > 0.0]
    print(len(sums))

main()
"#;
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("prog");
    let out = nsl(dir.path(), source, &["build", "-o", program.to_str().unwrap()]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let out = Command::new("sh")
        .arg("-c")
        .arg("ulimit -v 150000; exec ./prog")
        .current_dir(dir.path())
        .env("MALLOC_ARENA_MAX", "1")
        .env("MALLOC_PERTURB_", "165")
        .env("NSL_CPU_THREADS", "1")
        .output()
        .unwrap();
    assert!(out.status.success(), "{:?}: {}", out.status, String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8_lossy(&out.stdout), "500000000\n250\n1000000\n250\n");
}
