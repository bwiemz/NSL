use std::env;
use std::path::PathBuf;

fn main() {
    // Where the nsl-runtime static library lands in this target directory:
    // target/<profile>/, the copy cargo uplifts when nsl-runtime is built as a
    // root package. Only the path is computed; the file need not exist yet
    // (see the end of this function).
    let out_dir = env::var("OUT_DIR").unwrap();
    // OUT_DIR is something like target/debug/build/nsl-codegen-<hash>/out
    // The static lib is at target/<profile>/nsl_runtime.lib (Windows) or libnsl_runtime.a (Unix)
    let out_path = PathBuf::from(&out_dir);
    // Walk up from OUT_DIR to find the target/<profile> directory
    // OUT_DIR = target/debug/build/nsl-codegen-HASH/out → go up 3 levels to target/debug
    let target_profile = out_path
        .parent() // nsl-codegen-HASH
        .and_then(|p| p.parent()) // build
        .and_then(|p| p.parent()) // debug (or release)
        .expect("could not find target profile directory from OUT_DIR");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let lib_name = if target_os == "windows" && target_env == "msvc" {
        "nsl_runtime.lib"
    } else {
        "libnsl_runtime.a"
    };

    let lib_path = target_profile.join(lib_name);

    let rustflags = env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();

    // Pass the library path as an environment variable for linker.rs
    println!(
        "cargo:rustc-env=NSL_RUNTIME_LIB_PATH={}",
        lib_path.display()
    );
    println!("cargo:rustc-env=NSL_RUNTIME_RUSTFLAGS={rustflags}");
    // Only the path above is baked in; nothing in this crate's compile reads
    // the archive's bytes. `linker.rs` locates and checks the archive when
    // `nsl` links a program, so a rebuilt runtime is seen without rebuilding
    // this crate. Do NOT `rerun-if-changed` on the archive. `lib_path` is the
    // UPLIFTED copy, which cargo rewrites from whichever build last had
    // nsl-runtime as a root (`--workspace` or `-p nsl-runtime`, each with its
    // own feature set), and which is missing until such a build runs. Watching
    // it made this crate, and everything that links it, stale whenever two
    // feature sets alternated: on a built tree, most of every job of a GPU
    // certification lane went to rebuilding.
    println!("cargo:rerun-if-changed=build.rs");
}
