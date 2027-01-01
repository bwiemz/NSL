//! Crashes of programs that write files. A value in a saved dict that is not a
//! tensor was a segfault. Saving over a file the program had mapped (what
//! `load_mmap` reads, a weights file) cut it short under the map, and the next
//! read was a bus error.

use std::path::Path;
use std::process::{Command, Output};

fn nsl(dir: &Path, args: &[&str]) -> Output {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .current_dir(dir)
        .output()
        .expect("spawn nsl")
}

fn run(source: &str) -> (Output, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("main.nsl"), source).unwrap();
    (nsl(dir.path(), &["run", "main.nsl"]), dir)
}

/// A float and an int in the dict were both segfaults.
#[test]
fn a_dict_of_numbers_is_refused_when_compiled() {
    for (source, got) in [
        ("save_safetensors({\"b\": 1.5}, \"w.safetensors\")\n", "float"),
        (
            "let f = |x: int| x\nlet d = {\"b\": f(100000)}\nsave_safetensors(d, \"w.safetensors\")\n",
            "int",
        ),
    ] {
        let (out, dir) = run(source);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{source}\n{stderr}");
        let message = format!("`save_safetensors` writes tensors, and this dict's values are {got}");
        assert!(stderr.contains(&message), "{source}\n{stderr}");
        assert!(!dir.path().join("w.safetensors").exists(), "{source}");
    }
}

/// A struct through an untyped parameter, and what an untyped lambda hands
/// back: the compiler knows neither.
#[test]
fn a_value_the_compiler_does_not_know_stops_with_a_message() {
    let through_a_parameter = |saved: &str| {
        format!(
            "struct P:\n    x: int\n\nfn save_it(v):\n    \
             save_safetensors({saved}, \"w.safetensors\")\n\nsave_it(P(1))\n"
        )
    };
    for (source, message) in [
        (through_a_parameter("{\"b\": v}"), "the value under `b` is not a tensor."),
        (through_a_parameter("v"), "the first argument is not a dict of tensors"),
        (
            "let f = |x| x\nsave_safetensors({\"b\": f(none)}, \"w.safetensors\")\n".to_string(),
            "the value under `b` is `none` or zero, not a tensor",
        ),
    ] {
        let (out, dir) = run(&source);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{source}\n{stderr}");
        assert!(stderr.contains(message), "{source}\n{:?}\n{stderr}", out.status);
        assert!(!dir.path().join("w.safetensors").exists(), "{source}");
    }
}

/// Build `source` in `dir`. A test makes the files the program reads afterwards,
/// so that the compiler does not read them as weights.
#[cfg(unix)]
fn build(dir: &Path, source: &str, flags: &[&str]) -> std::path::PathBuf {
    std::fs::write(dir.join("main.nsl"), source).unwrap();
    let out = nsl(dir, &[&["build", "main.nsl", "-o", "prog"], flags].concat());
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    dir.join("prog")
}

/// The lines a successful run printed.
#[cfg(unix)]
fn printed(out: Output) -> Vec<String> {
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{:?}\n{stderr}", out.status);
    String::from_utf8_lossy(&out.stdout).lines().map(str::to_string).collect()
}

/// A safetensors file of one f32 tensor `w` of 100000 twos.
#[cfg(unix)]
fn write_weights(path: &Path) {
    let header = br#"{"w":{"dtype":"F32","shape":[100000],"data_offsets":[0,400000]}}"#;
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header);
    file.extend_from_slice(&2.0f32.to_le_bytes().repeat(100_000));
    std::fs::write(path, file).unwrap();
}

/// Each mapped file is saved over by its own name, a symlink or a hard link:
/// the tensor keeps its values, and the file holds what was saved. Unix only:
/// Windows refuses to truncate a mapped file, so the save fails there.
#[cfg(unix)]
#[test]
fn a_tensor_keeps_its_values_when_its_file_is_saved_over() {
    let dir = tempfile::tempdir().unwrap();
    // 100000 elements, so that the short file a save leaves ends pages early.
    let floats = 1.0f32.to_le_bytes().repeat(100_000);
    let tokens = 3u16.to_le_bytes().repeat(100_000);
    let mut source = String::new();
    let mut cases = Vec::new();
    let mut expected = Vec::new();
    for (data, dtype, sum) in [(&floats, 1, "100000"), (&tokens, 3, "300000")] {
        for name in ["itself", "symlink", "hard link"] {
            for writer in ["save_safetensors", "write_file"] {
                let file = format!("d{}", cases.len());
                let target = match name {
                    "itself" => file.clone(),
                    _ => format!("l{}", cases.len()),
                };
                let m = format!("m{}", cases.len());
                let (save, reload, new) = match writer {
                    "save_safetensors" => (
                        format!("save_safetensors({{\"a\": ones([4])}}, \"{target}\")"),
                        format!("int(sum(load_safetensors(\"{file}\")[\"a\"]))"),
                        "4",
                    ),
                    _ => (
                        format!("write_file(\"{target}\", \"new\")"),
                        format!("read_file(\"{file}\")"),
                        "new",
                    ),
                };
                source += &format!(
                    "let {m} = load_mmap(\"{file}\", {dtype})\n{save}\n\
                     print(int(sum({m})))\nprint({reload})\n"
                );
                expected.extend([sum.to_string(), new.to_string()]);
                cases.push((file, target, name, data));
            }
        }
    }
    let prog = build(dir.path(), &source, &[]);
    for (file, target, name, data) in &cases {
        std::fs::write(dir.path().join(file), data).unwrap();
        match *name {
            "symlink" => std::os::unix::fs::symlink(file, dir.path().join(target)).unwrap(),
            "hard link" => {
                std::fs::hard_link(dir.path().join(file), dir.path().join(target)).unwrap()
            }
            _ => {}
        }
    }
    let out = Command::new(prog).current_dir(dir.path()).output().expect("spawn the program");
    assert_eq!(printed(out), expected);
}

/// The runtime also maps the weights file a program is compiled with (`-w`),
/// and the weights file of a standalone build, and reads them again for every
/// model.
#[cfg(unix)]
#[test]
fn mapped_weights_keep_their_values_when_saved_over() {
    let dir = tempfile::tempdir().unwrap();
    write_weights(&dir.path().join("w.safetensors"));
    let model = "model M:\n    w: Tensor = zeros([100000])\n\n";

    let source = format!(
        "{model}let first = M()\n\
         save_safetensors({{\"w\": ones([2])}}, \"w.safetensors\")\n\
         let second = M()\n\
         print(int(sum(first.w)))\nprint(int(sum(second.w)))\n"
    );
    std::fs::write(dir.path().join("main.nsl"), source).unwrap();
    let out = nsl(dir.path(), &["run", "main.nsl", "-w", "w.safetensors"]);
    assert_eq!(printed(out), ["200000", "200000"]);

    write_weights(&dir.path().join("w.safetensors"));
    let source = format!(
        "{model}let first = M()\n\
         model_load(first, \"unused\")\n\
         write_file(\"prog.nslweights\", \"new\")\n\
         let second = M()\n\
         model_load(second, \"unused\")\n\
         print(int(sum(second.w)))\nprint(read_file(\"prog.nslweights\"))\n"
    );
    let flags = ["--standalone", "--embed-weights", "never", "-w", "w.safetensors"];
    let prog = build(dir.path(), &source, &flags);
    let out = Command::new(prog).current_dir(dir.path()).output().expect("spawn the program");
    assert_eq!(printed(out), ["200000", "new"]);
}

/// A file loaded again and again is mapped once: 15 maps of it would not fit
/// under the limit on address space. Linux only: other systems do not enforce
/// the limit.
#[cfg(target_os = "linux")]
#[test]
fn loading_one_file_again_maps_it_once() {
    let dir = tempfile::tempdir().unwrap();
    let source = "for i in range(15):\n    let m = load_mmap(\"big\", 1)\n    \
                  print(int(sum(m[0:4])))\nwrite_file(\"big\", \"new\")\nprint(\"written\")\n";
    build(dir.path(), source, &[]);
    // Sparse: 128 MiB that takes no disk.
    std::fs::File::create(dir.path().join("big")).unwrap().set_len(128 << 20).unwrap();
    let mut expected = vec!["0"; 15];
    expected.push("written");
    assert_eq!(printed(limited(dir.path(), "ulimit -v 800000")), expected);
}

/// Under a limit on file size that holds no copy of the map. Linux only, where
/// the copy is a file in memory that the limit applies to.
#[cfg(target_os = "linux")]
#[test]
fn where_no_copy_can_be_made_the_program_stops_and_the_file_stays() {
    let dir = tempfile::tempdir().unwrap();
    let source = "let m = load_mmap(\"big\", 1)\nprint(\"mapped\")\n\
                  write_file(\"big\", \"new\")\nprint(\"written\")\n";
    build(dir.path(), source, &[]);
    let len = 8 << 20;
    std::fs::File::create(dir.path().join("big")).unwrap().set_len(len).unwrap();
    // A shell counts the limit in KiB or in 512 bytes: either is under 8 MiB.
    // With SIGXFSZ ignored, a write past it fails instead of killing.
    let out = limited(dir.path(), "trap '' XFSZ && ulimit -f 1024");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{:?}\n{stderr}", out.status);
    assert_eq!(String::from_utf8_lossy(&out.stdout), "mapped\n", "{stderr}");
    assert!(stderr.contains("cannot write 'big': the program has this file mapped"), "{stderr}");
    assert_eq!(std::fs::metadata(dir.path().join("big")).unwrap().len(), len);
}

/// Run `dir`'s program under `limit`, a shell command.
#[cfg(target_os = "linux")]
fn limited(dir: &Path, limit: &str) -> Output {
    Command::new("sh")
        .args(["-c", &format!("{limit} && exec ./prog")])
        .current_dir(dir)
        .output()
        .expect("spawn sh")
}
