//! Data that left or entered a program wrong.
//!
//! * `save_safetensors`, `assert_close` and `tokenizer_decode` read a tensor's
//!   storage in order. On a transposed, stepped or expanded tensor that saved
//!   the wrong values (for an expand, bytes past the allocation), passed an
//!   assert on unequal tensors and decoded the wrong text.
//! * The dict `load_safetensors` returns iterated in a different order on
//!   every run.
//! * An int64 (or int32) value that f32 cannot hold was rounded without a word,
//!   by `load_safetensors` and by `nsl convert`.
//! * A `load_safetensors` file that existed at build time failed the build if
//!   any tensor in it was int64 (or F8, or F4, ...), though the program reads
//!   all of those.

use std::path::Path;
use std::process::{Command, Output};

use safetensors::tensor::{Dtype, SafeTensors, TensorView};

fn nsl(dir: &Path, args: &[&str]) -> Output {
    let stdlib = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib");
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", stdlib)
        .output()
        .expect("spawn nsl")
}

/// Run `source` in `dir` and return what it prints.
#[track_caller]
fn run(dir: &Path, source: &str) -> Vec<String> {
    std::fs::write(dir.join("p.nsl"), source).unwrap();
    let out = nsl(dir, &["run", "--target", "cpu", "p.nsl"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "failed:\n{source}\n{stderr}\n{stdout}");
    printed(&stdout)
}

/// The program's own lines: the compiler reports the weight files it reads.
fn printed(stdout: &str) -> Vec<String> {
    stdout
        .lines()
        .filter(|line| !line.starts_with("[nsl] "))
        .map(str::to_string)
        .collect()
}

/// Build `source` now and run it later, so a file it loads is read only by the
/// program: the compiler reads a `load_safetensors` file that exists when it
/// builds.
#[track_caller]
fn build(dir: &Path, source: &str) -> std::path::PathBuf {
    std::fs::write(dir.join("p.nsl"), source).unwrap();
    let binary = dir.join(format!("p{}", std::env::consts::EXE_SUFFIX));
    let out = nsl(
        dir,
        &["build", "p.nsl", "-o", binary.to_str().unwrap()],
    );
    assert!(
        out.status.success(),
        "build failed:\n{source}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    binary
}

fn write_safetensors(path: &Path, tensors: &[(&str, Dtype, Vec<usize>, Vec<u8>)]) {
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(name, dtype, shape, bytes)| {
            (*name, TensorView::new(*dtype, shape.clone(), bytes).unwrap())
        })
        .collect();
    safetensors::serialize_to_file(views, None, path).unwrap();
}

/// A saved tensor: its dtype, shape and values in file order.
fn saved(path: &Path, name: &str) -> (Dtype, Vec<usize>, Vec<f64>) {
    let bytes = std::fs::read(path).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let view = file.tensor(name).unwrap();
    let data = view.data();
    let values = match view.dtype() {
        Dtype::F64 => data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&b| f64::from_le_bytes(b))
            .collect(),
        Dtype::F32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f64::from(f32::from_le_bytes(b)))
            .collect(),
        Dtype::F16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f64::from(half::f16::from_le_bytes(b)))
            .collect(),
        Dtype::BF16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f64::from(half::bf16::from_le_bytes(b)))
            .collect(),
        other => panic!("{name}: unexpected dtype {other:?}"),
    };
    (view.dtype(), view.shape().to_vec(), values)
}

#[test]
fn assert_close_compares_a_views_elements() {
    let dir = tempfile::tempdir().unwrap();
    let got = run(
        dir.path(),
        "let a = tensor([[1.0, 2.0], [3.0, 4.0]])\n\
         let t = a.transpose(0, 1)\n\
         let e = tensor([[1.0, 2.0]]).expand([3, 2])\n\
         assert_close(t, tensor([[1.0, 3.0], [2.0, 4.0]]), 0.0, 0.0)\n\
         assert_close(tensor([[1.0, 3.0], [2.0, 4.0]]), t, 0.0, 0.0)\n\
         assert_close(t, t.contiguous(), 0.0, 0.0)\n\
         assert_close(t, t, 0.0, 0.0)\n\
         assert_close(e, tensor([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]]), 0.0, 0.0)\n\
         assert_close(e, e.contiguous(), 0.0, 0.0)\n\
         assert_close(t.to(bf16), t.contiguous().to(bf16), 0.0, 0.0)\n\
         print(\"ok\")\n",
    );
    assert_eq!(got, ["ok"]);

    // Unequal tensors whose storage is the same.
    for check in [
        "assert_close(a.transpose(0, 1), a, 0.0001, 0.0001)",
        "assert_close(a, a.transpose(0, 1), 0.0001, 0.0001)",
    ] {
        let source = format!("let a = tensor([[1.0, 2.0], [3.0, 4.0]])\n{check}\n");
        std::fs::write(dir.path().join("p.nsl"), &source).unwrap();
        let out = nsl(dir.path(), &["run", "--target", "cpu", "p.nsl"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "passed:\n{source}");
        assert!(stderr.contains("element 1 not close"), "{source}\n{stderr}");
    }
}

#[test]
fn save_safetensors_writes_a_views_elements_in_row_major_order() {
    let dir = tempfile::tempdir().unwrap();
    let got = run(
        dir.path(),
        "let a = arange(0.0, 6.0).reshape([2, 3])\n\
         let t = a.transpose(0, 1)\n\
         let e = tensor([[1.0, 2.0]]).expand([3, 2])\n\
         let c = a[:, 1]\n\
         let w = a.to(f64).transpose(0, 1)\n\
         let d: Dict<str, Tensor> = {\"t\": t, \"e\": e, \"c\": c, \"w\": w, \"a\": a}\n\
         save_safetensors(d, \"v.safetensors\")\n\
         print(t)\n",
    );
    assert_eq!(got, ["tensor([[0.0, 3.0], [1.0, 4.0], [2.0, 5.0]])"]);
    let file = dir.path().join("v.safetensors");
    let f32s = |shape: &[usize], values: &[f64]| (Dtype::F32, shape.to_vec(), values.to_vec());
    let transposed = [0.0, 3.0, 1.0, 4.0, 2.0, 5.0];
    assert_eq!(saved(&file, "t"), f32s(&[3, 2], &transposed));
    assert_eq!(saved(&file, "e"), f32s(&[3, 2], &[1.0, 2.0, 1.0, 2.0, 1.0, 2.0]));
    assert_eq!(saved(&file, "c"), f32s(&[2], &[1.0, 4.0]));
    // An f64 tensor is written as F64.
    assert_eq!(saved(&file, "w"), (Dtype::F64, vec![3, 2], transposed.to_vec()));
    assert_eq!(saved(&file, "a"), f32s(&[2, 3], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]));
}

#[test]
fn save_safetensors_writes_f16_and_bf16_as_they_are() {
    let dir = tempfile::tempdir().unwrap();
    run(
        dir.path(),
        "let a = tensor([[1.5, -2.0], [0.25, 3.0]])\n\
         let d: Dict<str, Tensor> = {\"h\": a.to(fp16), \"b\": a.to(bf16), \"ht\": a.to(fp16).transpose(0, 1)}\n\
         save_safetensors(d, \"half.safetensors\")\n",
    );
    let file = dir.path().join("half.safetensors");
    let values = vec![1.5, -2.0, 0.25, 3.0];
    assert_eq!(saved(&file, "h"), (Dtype::F16, vec![2, 2], values.clone()));
    assert_eq!(saved(&file, "b"), (Dtype::BF16, vec![2, 2], values));
    assert_eq!(
        saved(&file, "ht"),
        (Dtype::F16, vec![2, 2], vec![1.5, 0.25, -2.0, 3.0])
    );
    let got = run(
        dir.path(),
        "let d = load_safetensors(\"half.safetensors\")\nprint(d[\"h\"])\nprint(d[\"b\"])\n",
    );
    assert_eq!(got, ["tensor([[1.5, -2.0], [0.25, 3.0]])"; 2]);
}

#[cfg(feature = "tokenizer-onig")]
#[test]
fn tokenizer_decode_reads_ids_through_strides_in_any_dtype() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("words.json"),
        r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
            "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,
            "decoder":null,"model":{"type":"WordLevel","unk_token":"u",
            "vocab":{"u":0,"a":1,"b":2,"c":3,"d":4,"e":5,"f":6}}}"#,
    )
    .unwrap();
    let got = run(
        dir.path(),
        "let tok = byte_tokenizer_new()\n\
         let ids = tokenizer_encode(tok, \"abcdef\").reshape([2, 3]).transpose(0, 1)\n\
         print(tokenizer_decode(tok, ids))\n\
         print(tokenizer_decode(tok, tokenizer_encode(tok, \"a\").expand([3])))\n\
         print(tokenizer_decode(tok, ids.to(bf16)))\n\
         print(tokenizer_decode(tok, ids.to(fp16)))\n\
         print(tokenizer_decode(tok, ids.to(f64)))\n\
         let words = tokenizer_load(\"words.json\")\n\
         let w = tokenizer_encode(words, \"a b c d e f\").reshape([2, 3]).transpose(0, 1)\n\
         print(tokenizer_decode(words, w))\n\
         print(tokenizer_decode(words, w.to(bf16)))\n\
         print(tokenizer_decode(words, tokenizer_encode(words, \"e\").expand([3])))\n",
    );
    assert_eq!(
        got,
        [
            "adbecf",
            "aaa",
            "adbecf",
            "adbecf",
            "adbecf",
            "a d b e c f",
            "a d b e c f",
            "e e e",
        ]
    );
}

#[test]
fn a_loaded_state_dict_iterates_in_name_order_on_every_run() {
    let dir = tempfile::tempdir().unwrap();
    let names = [
        "W", "bb", "ids", "C", "big", "g", "T2", "A", "layer.10", "layer.2", "z", "_x",
    ];
    let binary = build(
        dir.path(),
        "let d = load_safetensors(\"o.safetensors\")\nfor name in d:\n    print(name)\n",
    );
    let one = 1.0f32.to_le_bytes().to_vec();
    let tensors: Vec<_> = names
        .iter()
        .map(|&name| (name, Dtype::F32, vec![1], one.clone()))
        .collect();
    write_safetensors(&dir.path().join("o.safetensors"), &tensors);

    let mut sorted = names.to_vec();
    sorted.sort_unstable();
    // Each process seeds its hash maps anew.
    for _ in 0..4 {
        let out = Command::new(&binary)
            .current_dir(dir.path())
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        assert_eq!(printed(&String::from_utf8_lossy(&out.stdout)), sorted);
    }
}

/// `nsl convert` writes an NSLM file of f32, so it refuses what the loaders do.
#[test]
fn convert_refuses_an_integer_f32_cannot_hold() {
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("i.nslm");
    let convert = |dtype: Dtype, bytes: Vec<u8>| {
        write_safetensors(&dir.path().join("i.safetensors"), &[("ids", dtype, vec![1], bytes)]);
        nsl(dir.path(), &["convert", "i.safetensors", "i.nslm"])
    };

    for (dtype, bytes, value) in [
        (Dtype::I64, 16_777_217i64.to_le_bytes().to_vec(), "16777217"),
        (Dtype::I32, (-16_777_217i32).to_le_bytes().to_vec(), "-16777217"),
    ] {
        let out = convert(dtype, bytes);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "converted {value}: {stderr}");
        assert!(
            stderr.contains("'ids'") && stderr.contains(value),
            "expected the name and {value}:\n{stderr}"
        );
        assert!(!output.exists(), "wrote an output for {value}");
    }

    let out = convert(Dtype::I64, 16_777_216i64.to_le_bytes().to_vec());
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let written = std::fs::read(&output).unwrap();
    assert!(
        written.ends_with(&16_777_216.0f32.to_le_bytes()),
        "the value is not in the output"
    );
}

#[test]
fn load_safetensors_refuses_an_integer_f32_cannot_hold() {
    let dir = tempfile::tempdir().unwrap();
    let binary = build(
        dir.path(),
        "let d = load_safetensors(\"i.safetensors\")\nprint(d[\"ids\"])\nprint(d[\"ids32\"])\n",
    );
    let file = dir.path().join("i.safetensors");
    let load = |i64s: [i64; 3], i32s: [i32; 3]| {
        write_safetensors(
            &file,
            &[
                (
                    "ids",
                    Dtype::I64,
                    vec![3],
                    i64s.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ),
                (
                    "ids32",
                    Dtype::I32,
                    vec![3],
                    i32s.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ),
            ],
        );
        Command::new(&binary)
            .current_dir(dir.path())
            .output()
            .unwrap()
    };

    // Above 2^24, but held exactly.
    let out = load([16_777_216, 33_554_432, -5], [16_777_216, -16_777_216, 7]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(
        printed(&String::from_utf8_lossy(&out.stdout)),
        [
            "tensor([16777216.0, 33554432.0, -5.0])",
            "tensor([16777216.0, -16777216.0, 7.0])"
        ]
    );

    for (i64s, i32s, name, value) in [
        ([1, 16_777_217, 2], [0, 0, 0], "'ids'", "16777217"),
        ([50256, i64::MAX, 2], [0, 0, 0], "'ids'", "9223372036854775807"),
        ([1, 2, 3], [0, -16_777_217, 0], "'ids32'", "-16777217"),
    ] {
        let out = load(i64s, i32s);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "loaded {value}: {stderr}");
        assert!(
            stderr.contains(name) && stderr.contains(value),
            "expected {name} and {value}:\n{stderr}"
        );
    }
}

/// The compiler reads a `load_safetensors` file that exists when it builds.
/// It must take any file the program can.
#[test]
fn a_file_present_at_build_time_may_hold_any_dtype_the_program_reads() {
    let dir = tempfile::tempdir().unwrap();
    write_safetensors(
        &dir.path().join("m.safetensors"),
        &[
            (
                "position_ids",
                Dtype::I64,
                vec![3],
                [0i64, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
            ("e4", Dtype::F8_E4M3, vec![2], vec![0x38, 0xC4]),
            ("e5", Dtype::F8_E5M2, vec![2], vec![0x3C, 0xC0]),
            ("fp4", Dtype::F4, vec![2], vec![0xE2]),
            ("u", Dtype::U8, vec![2], vec![0, 200]),
        ],
    );
    let out = run(
        dir.path(),
        "let d = load_safetensors(\"m.safetensors\")\n\
         for name in d:\n    print(d[name])\n",
    );
    assert_eq!(
        out,
        [
            "tensor([1.0, -3.0])",
            "tensor([1.0, -2.0])",
            "tensor([1.0, -4.0])",
            "tensor([0.0, 1.0, 2.0])",
            "tensor([0.0, 200.0])",
        ]
    );
}

/// The quantized loader keeps int32 as it is, and reads int64 as f32.
#[test]
fn load_quantized_safetensors_refuses_an_integer_f32_cannot_hold() {
    let dir = tempfile::tempdir().unwrap();
    let binary = build(
        dir.path(),
        "from nsl.quant.ops import load_quantized_safetensors\n\
         let d = load_quantized_safetensors(\"i.safetensors\", 0)\n\
         for name in d:\n    print(name)\n",
    );
    let file = dir.path().join("i.safetensors");
    let load = |i64s: [i64; 3]| {
        write_safetensors(
            &file,
            &[
                (
                    "ids",
                    Dtype::I64,
                    vec![3],
                    i64s.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ),
                // Stored natively, so no value of it is out of range.
                (
                    "ids32",
                    Dtype::I32,
                    vec![1],
                    16_777_217i32.to_le_bytes().to_vec(),
                ),
            ],
        );
        Command::new(&binary)
            .current_dir(dir.path())
            .output()
            .unwrap()
    };

    let out = load([16_777_216, 33_554_432, -5]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(
        printed(&String::from_utf8_lossy(&out.stdout)),
        ["ids", "ids32"]
    );

    for (i64s, value) in [
        ([1, 16_777_217, 2], "16777217"),
        ([50256, i64::MIN + 1, 2], "-9223372036854775807"),
    ] {
        let out = load(i64s);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "loaded {value}: {stderr}");
        assert!(
            stderr.contains("'ids'") && stderr.contains(value),
            "expected 'ids' and {value}:\n{stderr}"
        );
    }
}
