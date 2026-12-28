//! Programs that segfaulted, hit a Cranelift verifier error or printed a wrong
//! value: unpacking a dict or a batch, a tuple of dims, `sorted` and
//! `reversed` of a tensor, a dict key that is not a str, str methods with the
//! arguments Python allows, and a method that returns without a type.

use std::process::{Command, Output};

fn run_with(source: &str, flags: &[&str]) -> Output {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("main.nsl"), source).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .arg("run")
        .args(flags)
        .arg("main.nsl")
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .current_dir(dir.path())
        .output()
        .expect("spawn nsl")
}

/// The stdout lines of a program that must run.
#[track_caller]
fn prints_with(source: &str, flags: &[&str]) -> Vec<String> {
    let out = run_with(source, flags);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{source}\n{stderr}");
    String::from_utf8_lossy(&out.stdout).lines().map(str::to_string).collect()
}

#[track_caller]
fn assert_prints(source: &str, lines: &[&str]) {
    assert_eq!(prints_with(source, &[]), lines, "{source}");
}

/// Build `source` and run it with 150 MB of address space: what it makes in a
/// loop has to be released.
#[cfg(target_os = "linux")]
#[track_caller]
fn assert_runs_in_150_mb(source: &str) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("main.nsl"), source).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["build", "-o", "prog", "main.nsl"])
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .current_dir(dir.path())
        .output()
        .expect("spawn nsl");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let out = Command::new("sh")
        .args(["-c", "ulimit -v 150000; exec ./prog"])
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

/// The program is refused when compiled, with `message`.
#[track_caller]
fn assert_refused(source: &str, message: &str) {
    let out = run_with(source, &[]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{source}\n{stderr}");
    assert!(stderr.contains(message), "{source}\n{stderr}");
    assert!(!stderr.contains("Verifier"), "{source}\n{stderr}");
}

#[test]
fn a_loader_batch_unpacks_into_its_inputs_and_targets() {
    assert_prints(
        "\
let x = arange(0.0, 12.0).reshape([6, 2])
let y = arange(0.0, 6.0)
let loader = TensorLoader(x, y, batch_size=4)
let kept = []
for epoch in 0..3:
    for batch in loader:
        let (a, b) = batch
        kept.append(a)
        print(a.sum().item(), b.sum().item())
    for batch in loader:
        let [_, targets] = batch
        print(targets)
print(kept[0].sum().item(), kept[5].sum().item())
",
        &[
            "28 6",
            "38 9",
            "tensor([0.0, 1.0, 2.0, 3.0])",
            "tensor([4.0, 5.0])",
            "28 6",
            "38 9",
            "tensor([0.0, 1.0, 2.0, 3.0])",
            "tensor([4.0, 5.0])",
            "28 6",
            "38 9",
            "tensor([0.0, 1.0, 2.0, 3.0])",
            "tensor([4.0, 5.0])",
            "28 38",
        ],
    );
}

/// The two tensors an unpacked batch makes are released with their names.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_when_batches_are_unpacked() {
    assert_runs_in_150_mb(
        "\
let x = ones([16, 65536])
let loader = TensorLoader(x, x, batch_size=8)
let total = 0.0
for epoch in 0..100:
    for batch in loader:
        let (a, b) = batch
        total = total + a.sum().item() - b.sum().item()
print(total)
print(\"done\")
",
    );
}

/// `let (a, b) = batch` in a train step gives the gradients of `batch.x` and
/// `batch.y`: one step of SGD on `w` from zero, `loss = mean((a @ w - b)^2)`,
/// has gradient `-(2 / n) a^T b` = `-[[2, 3]]^T`.
#[test]
fn a_train_step_can_unpack_its_batch() {
    let source = "\
model M:
    w: Tensor = zeros([2, 1])

    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

let m = M()
let x = tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 4.0]])
let y = tensor([[1.0], [1.0], [1.0], [1.0]])
train(model = m, epochs = 1):
    data:
        let loader = TensorLoader(x, y, batch_size=4)
    optimizer: SGD(lr = 0.5)
    step(batch):
        let (a, b) = batch
        let d = m.forward(a) - b
        let loss = mean(d * d)

print(m.w)
";
    for flags in [&[][..], &["--source-ad"][..]] {
        assert_eq!(prints_with(source, flags), ["tensor([[1.0], [1.5]])"], "{flags:?}");
    }
}

#[test]
fn unpacking_any_other_dict_is_refused() {
    assert_refused(
        "let d = {\"x\": ones([2]), \"y\": zeros([2])}\nlet (a, b) = d\n",
        "a dict cannot be unpacked",
    );
    assert_refused(
        "let d = {\"x\": 1, \"y\": 2}\nlet (a, b) = d\n",
        "a dict cannot be unpacked",
    );
    assert_refused(
        "for (a, b) in [{\"x\": ones([1])}]:\n    print(a)\n",
        "a dict cannot be unpacked",
    );
    assert_refused("let (a, b) = 5\n", "a value of type int cannot be unpacked");
    assert_refused("let (a, b) = \"ab\"\n", "a value of type str cannot be unpacked");
    assert_refused(
        "for (a, b) in TensorLoader(ones([2, 2]), ones([2]), batch_size=2):\n    print(a)\n",
        "a data loader's loop binds one name",
    );
}

#[test]
fn indexing_a_value_that_is_not_a_list_stops_with_a_message() {
    let out = run_with("fn f(v):\n    let (a, b) = v\n\nf(ones([2]))\n", &[]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(19), "{stderr}");
    assert!(stderr.contains("it is a tensor, not a list"), "{stderr}");
}

/// PyTorch's values and gradients for `x = [[[1, 2], [3, 4]], [[5, 6], [8, 8]]]`
/// (`torch.amax` splits the gradient between the two 8s, as here).
#[test]
fn a_list_or_tuple_of_dims_reduces_over_all_of_them() {
    let source = "\
let x = tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [8.0, 8.0]]])
let dims = (0, 2)
let listed = [-1, 0]
for i in 0..2:
    print(x.sum((0, 1)))
    print(x.mean(dims))
    print(sum(x, listed, 0))
    print(x.max((1, 2)), x.min([0, 1]))
    print(x.max(dims, keepdim=true))
print(x.sum((2, 0, 1)), x.mean([0, 1, 2], keepdim=true).shape)
print(x.sum(dim=none), x.mean(none), max(x, dim=none))
print(reduce_max(x, dims, false))
let w = tensor([1.0, 10.0])
let (a, ga) = grad(x):
    sum(x.mean((0, 2)) * w)
print(ga)
let (b, gb) = grad(x):
    sum(x.max((0, 2)) * w)
print(a, b)
print(gb)
print(dims, listed)
";
    let once = [
        "tensor([17.0, 20.0])",
        "tensor([3.5, 5.75])",
        "tensor([14.0, 23.0])",
        "tensor([4.0, 8.0]) tensor([1.0, 2.0])",
        "tensor([[[6.0], [8.0]]])",
    ];
    let mut expected: Vec<&str> = once.iter().chain(once.iter()).copied().collect();
    expected.extend([
        "37.0 [1, 1, 1]",
        "37.0 4.625 8.0",
        "tensor([6.0, 8.0])",
        "tensor([[[0.25, 0.25], [2.5, 2.5]], [[0.25, 0.25], [2.5, 2.5]]])",
        "61.0 86.0",
        "tensor([[[0.0, 0.0], [0.0, 0.0]], [[0.0, 1.0], [5.0, 5.0]]])",
        "(0, 2) [-1, 0]",
    ]);
    for flags in [&[][..], &["--source-ad"][..], &["--deterministic"][..]] {
        assert_eq!(prints_with(source, flags), expected, "{flags:?}");
    }
}

#[test]
fn dims_that_cannot_be_reduced_are_refused() {
    let x = "let x = ones([2, 3])\n";
    for (call, message) in [
        ("x.argmax((0, 1))", "`argmax` looks along one dim"),
        ("x.sum(())", "`sum` was given an empty list of dims"),
        ("x.sum((0, 1.5))", "`sum` takes dims that are ints"),
        ("x.mean((1, -1))", "`mean`: dim -1 is listed twice"),
        ("x.max(\"a\")", "`max`: the dim must be an int, not str"),
    ] {
        assert_refused(&format!("{x}print({call})\n"), message);
    }
}

#[test]
fn sorted_orders_by_key_and_reverse_as_python_does() {
    assert_prints(
        "\
let xs = [3, -1, 2, -5]
print(sorted(xs, reverse=true))
print(sorted(xs, key=|x| x * x))
print(sorted(xs, key=|x| -x, reverse=true))
print(sorted([1.5, -2.0, 3.0], key=|v: float| abs(v)))
let words = [\"ccc\", \"a\", \"bb\", \"aa\", \"b\"]
print(sorted(words, key=|w| len(w)))
print(sorted(words, key=|w| len(w), reverse=true))
print(sorted(words, reverse=true, key=|w| (len(w), w)))
fn second(p: (int, str)) -> str:
    return p[1]
print(sorted([(2, \"b\"), (1, \"z\"), (2, \"a\")], key=second))
let k = 3
for i in 0..50:
    let _ = sorted(xs, key=|x| (x - k) * (x - k))
print(sorted(xs, key=|x| (x - k) * (x - k)))
let ts = [full([1], 3.0), full([1], 1.0), full([1], 2.0)]
print(sorted(ts, key=|t: Tensor| t.sum().item()))
print(sorted((2.5, -3.5, 1.0)))
print(sorted(ts))
print(sorted(ts, reverse=true))
",
        &[
            "[3, 2, -1, -5]",
            "[-1, 2, 3, -5]",
            "[-5, -1, 2, 3]",
            "[1.5, -2, 3]",
            "[\"a\", \"b\", \"bb\", \"aa\", \"ccc\"]",
            "[\"ccc\", \"bb\", \"aa\", \"a\", \"b\"]",
            "[\"ccc\", \"bb\", \"aa\", \"b\", \"a\"]",
            "[(2, \"a\"), (2, \"b\"), (1, \"z\")]",
            "[3, 2, -1, -5]",
            "[tensor([1.0]), tensor([2.0]), tensor([3.0])]",
            "[-3.5, 1, 2.5]",
            "[tensor([1.0]), tensor([2.0]), tensor([3.0])]",
            "[tensor([3.0]), tensor([2.0]), tensor([1.0])]",
        ],
    );
    // A tensor of several elements has no order, as in Python.
    let out = run_with("let t = ones([2])\nprint(sorted([t, t * 2.0]))\n", &[]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(19), "{stderr}");
    assert!(stderr.contains("cannot order tensors of more than one element"), "{stderr}");
}

/// The tuples a key function makes are released with the sort, and a key that
/// hands back the element itself leaves the list whole.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_when_sorting_by_tuple_keys() {
    assert_runs_in_150_mb(
        "\
let xs = [3, -1, 2, -5, 7, 9, 0, 4]
let pairs = [(2, \"b\"), (1, \"z\"), (2, \"a\")]
for i in 0..200000:
    let ys = sorted(xs, key=|x| (x * x, x))
    let zs = sorted(pairs, key=|p| p)
    if ys[1] != -1 or zs[0][1] != \"z\":
        print(ys, zs)
print(pairs)
print(\"done\")
",
    );
}

#[test]
fn walking_a_tensor_as_a_list_is_refused() {
    let t = "let t = tensor([3.0, 1.0, 2.0])\n";
    for (call, message) in [
        ("sorted(t)", "`sorted` takes a list, not Tensor"),
        ("reversed(t)", "`reversed` takes a list, not Tensor"),
        ("enumerate(t)", "`enumerate` takes a list, not Tensor"),
        ("zip([1], t)", "`zip` takes a list, not Tensor"),
        ("sorted(\"abc\")", "`sorted` takes a list, not str"),
        ("reversed({\"a\": 1})", "`reversed` takes a list, not dict"),
        ("enumerate([1], 1)", "`enumerate` takes 1 list and nothing else"),
        ("sorted([{\"a\": 1}])", "cannot order dict"),
        ("sorted([1], cmp=1)", "`sorted` has no argument `cmp`"),
        ("sorted([1], key=3)", "`key` must be a function, not int"),
        ("sorted([1], key=|x| ones([1]))", "cannot order by Tensor"),
    ] {
        assert_refused(&format!("{t}print({call})\n"), message);
    }
    // What the messages suggest.
    assert_prints(
        &format!("{t}print(sorted([x.item() for x in t]))\n"),
        &["[1, 2, 3]"],
    );
}

#[test]
fn filter_over_a_tensor_keeps_its_rows() {
    assert_prints(
        "\
let t = tensor([[1.0, 2.0], [-3.0, -4.0], [5.0, 6.0]])
let kept = filter(|row: Tensor| row.sum().item() > 0, t)
print(kept)
print(len(kept), kept[1])
print(filter(|c| c != \"a\", \"banana\"))
",
        &[
            "[tensor([1.0, 2.0]), tensor([5.0, 6.0])]",
            "2 tensor([5.0, 6.0])",
            "[\"b\", \"n\", \"n\"]",
        ],
    );
}

#[test]
fn a_dict_key_that_is_not_a_str_is_refused() {
    for source in [
        "let d: dict<str, int> = {}\nd[5] = 1\n",
        "let d = {\"a\": 1}\nprint(d[5])\n",
        "let d = {}\nd[5] = 1\nprint(d[\"a\"])\nd[6] = 2\n",
        "let d = {(1, 2): 3}\nprint(d)\n",
        "let d = {1.5: 3}\nprint(d)\n",
    ] {
        assert_refused(source, "a dict key must be a str");
    }
    assert_refused("let d: dict<int, int> = {}\nprint(d)\n", "a dict's keys are strs, not int");
    assert_refused("let d = {\"a\": 1}\nprint(d[1:2])\n", "a dict is read by one str key");
    assert_prints(
        "\
let d: dict<str, int> = {}
d[\"a\"] = 1
d[\"b\" + \"c\"] = d[\"a\"] + 4
d[f\"k{3}\"] = 9
print(d[\"a\"], d[\"bc\"], d[\"k3\"], len(d), \"a\" in d)
",
        &["1 5 9 3 true"],
    );
}

/// Each line is what Python 3 prints for the same call.
#[test]
fn split_and_strip_take_the_arguments_pythons_do() {
    assert_prints(
        "\
let s = \"  a b\\t c,,d  \"
print(s.split())
print(s.split(maxsplit=1))
print(s.split(none, 2))
print(s.split(\",\"))
print(s.split(\",\", 1))
print(s.split(sep=\"b\", maxsplit=-1))
print(\"<\" + s.strip() + \">\")
print(\"<\" + s.strip(\" d\") + \">\")
print(\"<\" + s.strip(none) + \">\")
print(\"<\" + \"xxhixx\".strip(\"x\") + \">\")
print(\"\".split(), \"   \".split(), \"\".split(\",\"))
",
        &[
            "[\"a\", \"b\", \"c,,d\"]",
            "[\"a\", \"b\\t c,,d  \"]",
            "[\"a\", \"b\", \"c,,d  \"]",
            "[\"  a b\\t c\", \"\", \"d  \"]",
            "[\"  a b\\t c\", \",d  \"]",
            "[\"  a \", \"\\t c,,d  \"]",
            "<a b\t c,,d>",
            "<a b\t c,,>",
            "<a b\t c,,d>",
            "<hi>",
            "[] [] [\"\"]",
        ],
    );
}

#[test]
fn str_methods_refuse_arguments_they_cannot_take() {
    let s = "let s = \"a b\"\n";
    for (call, message) in [
        ("s.upper(1)", "str.upper() takes no arguments"),
        ("s.strip(1)", "str.strip() takes a str or none, not int"),
        ("s.split(\"a\", 1, 2)", "str.split() takes `sep` and `maxsplit`"),
        ("s.split(maxsplit=\"1\")", "str.split() takes an int, not str"),
        ("s.replace(\"a\")", "str.replace() takes 2 arguments"),
        ("s.join([1, 2])", "str.join() takes a list of strs"),
        ("s.find()", "str.find() takes 1 argument"),
        ("s.startswith(prefix=\"a\")", "str.startswith() takes one argument, by position"),
    ] {
        assert_refused(&format!("{s}print({call})\n"), message);
    }
}

/// A bare `return` was a verifier error in a method with no return type, and
/// wherever a value was declared.
#[test]
fn a_bare_return_leaves_a_method_and_is_refused_where_a_value_is_declared() {
    assert_prints(
        "\
model M:
    w: Tensor = ones([2])

    fn log(self, n: int):
        if n > 0:
            return
        print(n)

let m = M()
m.log(1)
m.log(0)
",
        &["0"],
    );
    assert_refused(
        "fn f(x: Tensor) -> Tensor:\n    return\n\nprint(f(ones([2])))\n",
        "`return` gives no value",
    );
}

#[test]
fn a_method_that_returns_a_value_without_a_type_is_refused() {
    assert_refused(
        "\
model M:
    w: Tensor = ones([2])

    fn forward(self, x):
        return x * 2.0

let m = M()
print(m.forward(ones([2])))
",
        "this method returns a value but declares no return type",
    );
    assert_prints(
        "\
model M:
    w: Tensor = ones([2])

    fn log(self):
        return

    fn forward(self, x) -> Tensor:
        self.log()
        return x * 2.0

let m = M()
print(m.forward(ones([2])))
",
        &["tensor([2.0, 2.0])"],
    );
}

/// The runtime tells a str from a container by its first bytes, which a str
/// built at run time may well spell.
#[test]
fn a_str_that_spells_a_container_header_is_a_key() {
    assert_prints(
        "\
let d = {\"a\": 1}
for w in \"NSLDICT NSLLIST TLSNegotiation TLSN\".split(\" \"):
    d[w] = len(w)
print(d)
print(d[\"NSL\" + \"DICT\"], \"nsllist\".upper() in d, d[\"tlsn\".upper()])
",
        &[
            "{\"a\": 1, \"NSLDICT\": 7, \"NSLLIST\": 7, \"TLSNegotiation\": 14, \"TLSN\": 4}",
            "7 true 4",
        ],
    );
    let out = run_with(
        "\
fn put(d: Dict<str, int>, k):
    d[k] = 1

let d = {\"a\": 1}
put(d, ones([2]))
print(d)
",
        &[],
    );
    assert_eq!(out.status.code(), Some(19), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(String::from_utf8_lossy(&out.stderr).contains("a dict key must be a str"));
}

#[test]
fn a_dim_of_none_is_no_dim_when_given_by_position() {
    assert_prints(
        "\
fn largest(t) -> Tensor:
    return reduce_max(t, none, false)

let x = tensor([[1.0, 5.0], [7.0, 3.0]])
print(reduce_max(x, none, false), reduce_max(x, none, true))
print(largest(x))
",
        &["tensor(7.0) tensor([[7.0]])", "tensor(7.0)"],
    );
    assert_refused(
        "\
fn total(t) -> Tensor:
    return sum(t, none, false)

print(total(ones([2, 2])))
",
        "only together with a `dim`",
    );
}

/// `@vmap` puts a batch axis first: dims that are not moved past it would
/// reduce the batch.
#[test]
fn vmap_moves_listed_dims_past_the_batch_axis_or_refuses_them() {
    // Two examples of shape [2, 3].
    assert_prints(
        "\
@vmap
fn total(x: Tensor) -> Tensor:
    return sum(x, (0, 1))

@vmap
fn rows(x: Tensor) -> Tensor:
    return sum(x, [-1])

let x = arange(0.0, 12.0).reshape([2, 2, 3])
print(total(x))
print(rows(x))
",
        &["tensor([15.0, 51.0])", "tensor([[3.0, 12.0], [21.0, 30.0]])"],
    );
    for body in [
        "    return x.sum((0, 1))",
        "    return x.mean([0])",
        "    let d = (0, 1)\n    return sum(x, d)",
        "    return sum(x.relu(), (0, 1))",
        "    return sum(x, (0, 1)).unsqueeze(0)",
        "    return reduce_max(x, (0, 1), false)",
        "    let a = 0\n    return sum(x, (a, 1))",
    ] {
        assert_refused(
            &format!(
                "@vmap\nfn f(x: Tensor) -> Tensor:\n{body}\n\n\
                 print(f(arange(0.0, 12.0).reshape([2, 2, 3])))\n"
            ),
            "a reduction over several dims",
        );
    }
}
