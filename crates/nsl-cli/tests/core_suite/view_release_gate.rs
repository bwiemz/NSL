//! A view is a handle of its own, and a name bound to another's tensor holds a
//! reference of its own: a function returning either hands its caller a
//! tensor a list may release. Keeping them made a key-value cache built from
//! `.reshape(..).transpose(..)` results grow without bound.

use std::process::Command;

fn root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Build `source`, run it, and return its stdout.
#[track_caller]
fn stdout_of(source: &str) -> String {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("main.nsl"), source).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["run", "main.nsl"])
        .env("NSL_STDLIB_PATH", root().join("stdlib"))
        .current_dir(dir.path())
        .output()
        .expect("spawn nsl");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{source}\n{stderr}");
    String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n")
}

/// Build `source` and run it with 150 MB of address space: what it makes in a
/// loop has to be released.
#[cfg(target_os = "linux")]
#[track_caller]
fn assert_runs_in_150_mb(source: &str) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("main.nsl"), source).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["build", "-o", "prog", "main.nsl"])
        .env("NSL_STDLIB_PATH", root().join("stdlib"))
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

/// 500 replacements of a 1 MB list element with what `body` returns.
#[cfg(target_os = "linux")]
fn replacing_a_cache_entry(body: &str) -> String {
    format!(
        "\
fn next(prev: Tensor, grow: bool) -> Tensor:
{body}
fn main():
    let cache = [ones([512, 512])]
    for i in range(500):
        cache[0] = next(cache[0], i < 0)
    print(cache[0].shape)
    print(\"done\")

main()
"
    )
}

#[cfg(target_os = "linux")]
#[test]
fn a_view_returned_to_a_list_is_released_with_it() {
    for view in [
        "(prev + 1.0).reshape([512, 512])",
        "(prev + 1.0).transpose(0, 1)",
        "(prev + 1.0).unsqueeze(0).reshape([512, 512])",
        "(prev + 1.0).expand([512, 512]).reshape([512, 512])",
        "(prev + 1.0).contiguous()",
        "(prev + 1.0).to(f32)",
        "prev.reshape([512, 512]) + 1.0",
    ] {
        assert_runs_in_150_mb(&replacing_a_cache_entry(&format!("    return {view}\n")));
    }
    // A view of a local, as `(h @ w).reshape(..).transpose(..)` names it.
    assert_runs_in_150_mb(&replacing_a_cache_entry(
        "    let v = prev + 1.0\n    let w = v.reshape([512, 512]).transpose(0, 1)\n    return w\n",
    ));
}

#[cfg(target_os = "linux")]
#[test]
fn a_returned_alias_of_a_local_is_released() {
    assert_runs_in_150_mb(&replacing_a_cache_entry(
        "    let kr = prev + 1.0\n    let k = kr\n    if grow:\n        k = prev + 2.0\n    return k\n",
    ));
    assert_runs_in_150_mb(&replacing_a_cache_entry(
        "    let a = prev + 1.0\n    let b = a\n    let c = b\n    return c\n",
    ));
}

/// Views of parameters, list elements and model fields, and aliases that are
/// listed, captured, swapped or returned twice: each is read again after the
/// list lets go of it.
const READ_AGAIN: &str = r#"fn view_of_param(x: Tensor) -> Tensor:
    return x.reshape([2, 4])

fn transposed(x: Tensor) -> Tensor:
    return x.transpose(0, 1)

fn unsqueezed(x: Tensor) -> Tensor:
    return x.unsqueeze(0)

fn expanded(x: Tensor) -> Tensor:
    return x.expand([2, 4, 2])

fn contig(x: Tensor) -> Tensor:
    return x.contiguous()

fn same_to(x: Tensor) -> Tensor:
    return x.to(f32)

model M:
    w: Tensor = arange(0.0, 8.0).reshape([2, 4])

    fn view_w(self) -> Tensor:
        return self.w.transpose(0, 1)

    fn whole_w(self) -> Tensor:
        return self.w.contiguous()

fn alias_param(x: Tensor, flag: bool) -> Tensor:
    let k = x + 0.0
    if flag:
        k = x
    return k

fn alias_local(x: Tensor, flag: bool) -> Tensor:
    let a = x + 1.0
    let b = a
    if flag:
        b = x + 2.0
    return b

fn alias_twice(x: Tensor) -> (Tensor, Tensor):
    let a = x + 3.0
    let b = a
    return (a, b)

fn swapped(x: Tensor) -> (Tensor, Tensor):
    let a = x + 1.0
    let b = x + 2.0
    let t = a
    a = b
    b = t
    return (a, b)

fn alias_listed(x: Tensor, keep: List<Tensor>) -> Tensor:
    let a = x + 4.0
    let b = a
    keep.append(a)
    return b

fn alias_captured(x: Tensor) -> (Tensor, float):
    let a = x + 5.0
    let b = a
    let f = |y: float| float(sum(a)) + y
    return (b, f(1.0))

fn show(label: str, t: Tensor):
    print(f"{label} {float(sum(t))} {t.shape}")

fn main():
    let base = arange(0.0, 8.0)
    let m = M()
    let held = [base.reshape([2, 4]), base.reshape([2, 4])]
    let cache = [base.reshape([2, 4]), base.reshape([2, 4]), base.reshape([2, 4]), base.reshape([2, 4])]
    let pairs = [base.reshape([2, 4]), base.reshape([2, 4])]
    let keep = [base.reshape([2, 4])]
    let g = base.reshape([2, 4])
    for i in range(6):
        cache[0] = view_of_param(g)
        cache[1] = transposed(cache[0])
        cache[2] = unsqueezed(cache[1])
        cache[3] = expanded(cache[2])
        cache[0] = contig(cache[1])
        cache[1] = same_to(cache[1])
        cache[2] = contig(g)
        cache[3] = same_to(g)
        held[0] = m.view_w()
        held[1] = m.whole_w()
        cache[0] = view_of_param(cache[0])
        cache[0] = view_of_param(cache[0])
        cache[1] = alias_param(cache[1], true)
        cache[1] = alias_param(cache[1], false)
        cache[2] = alias_local(g, true)
        cache[3] = alias_local(cache[3], false)
        let (p, q) = alias_twice(g)
        pairs[0] = p
        pairs[1] = q
        pairs[0] = g + float(i)
        show("twice", pairs[1])
        let (r, s) = swapped(g)
        pairs[0] = r
        pairs[1] = s
        pairs[0] = g + float(i)
        show("swapped", pairs[1])
        cache[0] = alias_listed(g, keep)
        cache[0] = g + float(i)
        show("listed", keep[len(keep) - 1])
        let (c, fc) = alias_captured(g)
        cache[1] = c
        cache[1] = g + 0.0
        print(fc)
        let junk = full([2, 4], 99.0)
        for j in range(4):
            show("cache", cache[j])
        show("held", held[0])
        show("held", held[1])
        show("w", m.w)
        show("g", g)
        show("base", base)

main()
"#;

const PRINTED: &str = "\
twice 52 [2, 4]
swapped 36 [2, 4]
listed 60 [2, 4]
69
cache 28 [2, 4]
cache 28 [2, 4]
cache 44 [2, 4]
cache 36 [2, 4]
held 28 [4, 2]
held 28 [2, 4]
w 28 [2, 4]
g 28 [2, 4]
base 28 [8]
twice 52 [2, 4]
swapped 36 [2, 4]
listed 60 [2, 4]
69
cache 36 [2, 4]
cache 28 [2, 4]
cache 44 [2, 4]
cache 36 [2, 4]
held 28 [4, 2]
held 28 [2, 4]
w 28 [2, 4]
g 28 [2, 4]
base 28 [8]
twice 52 [2, 4]
swapped 36 [2, 4]
listed 60 [2, 4]
69
cache 44 [2, 4]
cache 28 [2, 4]
cache 44 [2, 4]
cache 36 [2, 4]
held 28 [4, 2]
held 28 [2, 4]
w 28 [2, 4]
g 28 [2, 4]
base 28 [8]
twice 52 [2, 4]
swapped 36 [2, 4]
listed 60 [2, 4]
69
cache 52 [2, 4]
cache 28 [2, 4]
cache 44 [2, 4]
cache 36 [2, 4]
held 28 [4, 2]
held 28 [2, 4]
w 28 [2, 4]
g 28 [2, 4]
base 28 [8]
twice 52 [2, 4]
swapped 36 [2, 4]
listed 60 [2, 4]
69
cache 60 [2, 4]
cache 28 [2, 4]
cache 44 [2, 4]
cache 36 [2, 4]
held 28 [4, 2]
held 28 [2, 4]
w 28 [2, 4]
g 28 [2, 4]
base 28 [8]
twice 52 [2, 4]
swapped 36 [2, 4]
listed 60 [2, 4]
69
cache 68 [2, 4]
cache 28 [2, 4]
cache 44 [2, 4]
cache 36 [2, 4]
held 28 [4, 2]
held 28 [2, 4]
w 28 [2, 4]
g 28 [2, 4]
base 28 [8]
";

#[test]
fn what_a_view_or_alias_still_holds_is_not_freed() {
    assert_eq!(stdout_of(READ_AGAIN), PRINTED);
}
