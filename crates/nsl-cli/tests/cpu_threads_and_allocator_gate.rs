//! A compiled program keeps its kernel threads from one op to the next, and
//! keeps freed memory in its heap. Neither may change a result.

use std::path::Path;
use std::process::Command;

fn nsl(dir: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"))
        .output()
        .unwrap()
}

fn program(dir: &Path) -> std::path::PathBuf {
    dir.join(format!("prog{}", std::env::consts::EXE_SUFFIX))
}

fn build(dir: &Path, source: &str, flags: &[&str]) {
    std::fs::write(dir.join("program.nsl"), source).unwrap();
    let binary = program(dir);
    let out = nsl(dir, &[&["build", "program.nsl", "-o", binary.to_str().unwrap()], flags].concat());
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

/// Runs the built program with the allocator and thread variables of this process
/// replaced by `env`.
fn run(dir: &Path, env: &[(&str, &str)]) -> String {
    let mut command = Command::new(program(dir));
    for name in ["NSL_CPU_THREADS", "GLIBC_TUNABLES", "MALLOC_MMAP_THRESHOLD_", "MALLOC_TRIM_THRESHOLD_", "MALLOC_TOP_PAD_", "MALLOC_ARENA_MAX"] {
        command.env_remove(name);
    }
    let out = command.current_dir(dir).envs(env.iter().copied()).output().unwrap();
    assert!(out.status.success(), "{env:?} {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

/// Ops large enough to be split: matrix products, elementwise ops on whole and
/// on strided operands and with broadcasting, softmax along both axes, f32 and
/// f64, and a few training steps through the tape or source AD. Around them,
/// empty tensors and a rank-0 one.
const KERNELS: &str = r#"model Net:
    a: Tensor = ones([256, 256]) * 0.004
    b: Tensor = ones([256]) * 0.1

    fn forward(self, x: Tensor) -> Tensor:
        return tanh(x @ self.a + self.b)

let x = randn([512, 256])
let w = randn([256, 512])
print(sum(x @ w).item())
print(sum(x.transpose(0, 1) @ x).item())
print(sum(x * x + x - x / 3.0).item())
print(sum(exp(x * 0.1) + ones([256])).item())
print(sum(x.transpose(0, 1) * w).item())
print(sum(softmax(x, 0) * gelu(x)).item())
print(sum(softmax(x, 1) * log_softmax(x, 1)).item())
let d: Tensor<[600, 700], f64> = full([600, 700], 0.1)
print(sum(exp(d) * d).item())
let nothing = zeros([0, 256])
print(sum(exp(nothing @ w)).item(), sum(w @ zeros([512, 0])).item())
print(exp(sum(x) * 0.001).item())

let m = Net()
train(model = m, epochs = 3):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let out = m.forward(x)
        let loss = mean(out * out)
    callbacks:
        on_epoch(epoch, loss):
            print(loss)
print(sum(m.a).item(), sum(m.b).item())
"#;

/// The same bits on one thread, on the pool's, and with more threads asked for
/// than a pool holds.
#[test]
fn the_thread_count_changes_no_result() {
    for flags in [&[][..], &["--source-ad"][..]] {
        let dir = tempfile::tempdir().unwrap();
        build(dir.path(), KERNELS, flags);
        let one = run(dir.path(), &[("NSL_CPU_THREADS", "1")]);
        assert_eq!(one.lines().count(), 14, "{one}");
        for threads in ["2", "4", "7", "40"] {
            assert_eq!(run(dir.path(), &[("NSL_CPU_THREADS", threads)]), one, "{flags:?}, {threads} threads");
        }
        assert_eq!(run(dir.path(), &[]), one, "{flags:?}, default threads");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn a_program_keeps_its_kernel_threads() {
    let dir = tempfile::tempdir().unwrap();
    build(
        dir.path(),
        r#"fn work() -> int:
    let x = ones([1000000])
    print(sum(exp(x)).item())
    return 0

let r = work()
print(read_file("/proc/self/status"))
"#,
        &[],
    );
    for threads in ["1", "4"] {
        let status = run(dir.path(), &[("NSL_CPU_THREADS", threads)]);
        let kept = status.lines().find_map(|l| l.strip_prefix("Threads:")).expect("a thread count");
        assert_eq!(kept.trim(), threads, "{status}");
    }
}

/// Two freed 16 MB tensors: they stay in the heap, unless the user's own
/// settings have glibc map such blocks, which it then unmaps.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[test]
fn freed_tensors_stay_in_the_heap_unless_the_user_says_otherwise() {
    let dir = tempfile::tempdir().unwrap();
    build(
        dir.path(),
        r#"fn work() -> int:
    let x = ones([4000000])
    print(sum(x + x).item())
    return 0

let r = work()
print(read_file("/proc/self/maps"))
"#,
        &[],
    );
    let heap_bytes = |env: &[(&str, &str)]| {
        let maps = run(dir.path(), env);
        let line = maps.lines().find(|l| l.ends_with("[heap]")).expect("a heap");
        let (start, end) = line.split_whitespace().next().unwrap().split_once('-').unwrap();
        u64::from_str_radix(end, 16).unwrap() - u64::from_str_radix(start, 16).unwrap()
    };
    let kept = heap_bytes(&[]);
    assert!(kept >= 16 << 20, "the default heap holds {kept} bytes");
    for env in [("MALLOC_MMAP_THRESHOLD_", "131072"), ("GLIBC_TUNABLES", "glibc.malloc.mmap_threshold=131072")] {
        let mapped = heap_bytes(&[env]);
        assert!(mapped < 8 << 20, "{env:?}: the heap holds {mapped} bytes");
    }
}
