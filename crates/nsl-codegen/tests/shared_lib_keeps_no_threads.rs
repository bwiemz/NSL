//! A shared library built from a script has a `main` too. Running it in a host
//! process must leave no threads behind: the host may unload the library, and a
//! worker still waiting inside it would then run code that is gone.
//!
//! Needs the `nsl` binary, like `exported_symbols_are_dlsym_findable`.

#![cfg(target_os = "linux")]

use std::process::Command;

fn kernel_workers() -> Vec<String> {
    std::fs::read_dir("/proc/self/task")
        .unwrap()
        .filter_map(|task| std::fs::read_to_string(task.unwrap().path().join("comm")).ok())
        .filter(|name| name.starts_with("nsl-cpu-"))
        .collect()
}

#[test]
fn main_in_a_shared_library_keeps_no_kernel_threads() {
    let tmp = tempfile::TempDir::new().unwrap();
    let source = tmp.path().join("script.nsl");
    // Large enough to be split among threads.
    std::fs::write(&source, "let x = ones([1000000])\nprint(sum(exp(x)).item())\n").unwrap();
    let library = tmp.path().join("libscript.so");
    let mut nsl = std::env::current_exe().unwrap();
    // `<profile>/build/<package>/<hash>/out/<test>`: up to `<profile>`.
    while !nsl.ends_with("build") {
        assert!(nsl.pop(), "test executable is not under a `build` directory");
    }
    nsl.pop();
    let status = Command::new(nsl.join("nsl"))
        .env("NSL_STDLIB_PATH", std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"))
        .args(["build", "--shared-lib"])
        .arg(&source)
        .arg("-o")
        .arg(&library)
        .status()
        .expect("nsl build");
    assert!(status.success(), "nsl build --shared-lib failed");

    // Before the library reads it, and before this process has other threads
    // that could read the environment.
    // SAFETY: this test is alone in its binary.
    unsafe { std::env::set_var("NSL_CPU_THREADS", "4") };
    // SAFETY: the library was built above from a script that only prints.
    let library = unsafe { libloading::Library::new(&library) }.expect("load shared lib");
    // SAFETY: the signature `compile_main` declares.
    let main: libloading::Symbol<unsafe extern "C" fn(i32, i64) -> i32> =
        unsafe { library.get(b"main") }.expect("the script's main");
    assert_eq!(unsafe { main(0, 0) }, 0);
    assert_eq!(kernel_workers(), Vec::<String>::new());
}
