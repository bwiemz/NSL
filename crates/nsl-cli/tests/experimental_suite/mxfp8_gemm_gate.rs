//! `train(..., precision="bf16", gemm_dtype="mxfp8")`: the GEMMs that read a
//! parameter run in MXFP8. `NSL_MXFP8_GEMMS=1` at build time does the same for
//! a train block that does not write `gemm_dtype=`.
//!
//! The fixture (`fixtures/attn_layout.nsl`, two pre-norm blocks of
//! grouped-query attention and a SwiGLU MLP under a tied LM head) trains on
//! the production flag line with `precision="bf16"`, 8 micro-batches of
//! 2 × 128 tokens in 4 optimizer updates. Each block has seven projections
//! (q, k, v, o, gate, up, down), so every micro-batch runs 14 forward
//! projections, 14 input gradients and 14 weight gradients.
//!
//! * **CPU builds:** the key plans the 28 projection GEMMs of the two blocks
//!   (14 forward, 14 input gradients) MXFP8, records `gemm=mxfp8` in the
//!   program's execution fingerprint and declares it to the runtime; the
//!   build variable compiles the same program; a bf16 build does none of it.
//!   Every combination the key refuses is a compile error naming what to drop.
//! * **GPU** (`#[ignore]`):
//!   - every projection GEMM runs MXFP8 (the runtime's `[mxfp8]` counts), none
//!     declines, and a parameter's two weight images are quantized once per
//!     optimizer step and reused by the other micro-batch;
//!   - two runs under `--deterministic` give the same loss stream and weights,
//!     bit for bit, and so does a run built with the variable instead of the
//!     key, and a run that quantizes every operand for its own GEMM
//!     (`NSL_MX_DUAL_QUANT=0 NSL_MX_SHARED_QUANT=0`) instead of once per
//!     value (a weight's two images, a gradient's two operands, an input
//!     q, k and v share), which serves every shared read and misses none;
//!   - the losses stay within MXFP8 distance of the bf16 run;
//!   - without the key or the variable nothing runs MXFP8.

use std::process::Command;

fn repo_root() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

const PROD: &[&str] = &[
    "--source-ad",
    "--checkpoint-blocks",
    "--checkpoint-selective",
    "--fuse-rmsnorm-backward",
    "--fuse-wgrad-accum",
];

struct Out {
    stdout: String,
    stderr: String,
}

/// How a run asks for MXFP8 GEMMs.
#[derive(Clone, Copy, PartialEq)]
enum Mx {
    /// Not at all: bf16 GEMMs.
    Off,
    /// `gemm_dtype="mxfp8"` in the train header.
    Key,
    /// `NSL_MXFP8_GEMMS=1` in the build environment, the header unchanged.
    Env,
}

const KEY: &str = r#", gemm_dtype="mxfp8""#;

/// The fixture with `precision="bf16"` and `header` spliced into its train
/// header.
fn source(header: &str) -> String {
    let root = repo_root();
    let src = std::fs::read_to_string(root.join("crates/nsl-cli/tests/fixtures/attn_layout.nsl"))
        .expect("attn_layout fixture missing")
        .replace(
            "attn: ATTN = ATTN(",
            "attn: GroupedQueryAttention = GroupedQueryAttention(",
        )
        .replace("NH, NKV, 64, DROP,", "4, 2, 64, 0.0,")
        .replace("# GPU_PLACEMENT", "m.to(cuda)")
        .replace(
            "grad_accumulation=2):",
            &format!("grad_accumulation=2, precision=\"bf16\"{header}):"),
        );
    assert!(
        src.contains(&format!("precision=\"bf16\"{header}):")),
        "fixture edit did not apply"
    );
    src
}

fn tmp_dir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("nsl_mxfp8_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(tag: &str, mx: Mx, deterministic: bool) -> Out {
    run_with(tag, mx, deterministic, &[])
}

/// [`run`] with extra environment for the run (`extra`).
fn run_with(tag: &str, mx: Mx, deterministic: bool, extra: &[(&str, &str)]) -> Out {
    let root = repo_root();
    let src = source(if mx == Mx::Key { KEY } else { "" });
    let tmp = tmp_dir(tag);
    let prog = tmp.join("p.nsl");
    std::fs::write(&prog, &src).unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_nsl"));
    cmd.args(["run", "--seed", "7"]).args(PROD);
    if deterministic {
        // Keep the attention backward on the tensor-core kernels, which are
        // deterministic themselves (one writer per output element). Before
        // #894 `--deterministic` sent it to the CPU reference, which reads no
        // bf16.
        cmd.arg("--deterministic").env("NSL_FLASH_BWD_CPU", "0");
    }
    cmd.arg(&prog)
        .current_dir(&tmp)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .env("NSL_BF16_LT_COUNTER", "1")
        .env_remove("NSL_MXFP8_GEMMS")
        .env_remove("NSL_MX_DUAL_QUANT")
        .env_remove("NSL_MX_SHARED_QUANT");
    if mx == Mx::Env {
        cmd.env("NSL_MXFP8_GEMMS", "1");
    }
    for (k, v) in extra {
        cmd.env(k, v);
    }
    let o = cmd.output().expect("spawn nsl run");
    let _ = std::fs::remove_dir_all(&tmp);
    let (stdout, stderr) = (
        String::from_utf8_lossy(&o.stdout).to_string(),
        String::from_utf8_lossy(&o.stderr).to_string(),
    );
    assert!(
        o.status.success(),
        "{tag} failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    Out { stdout, stderr }
}

fn section(stdout: &str, begin: &str, end: &str) -> Vec<String> {
    stdout
        .split(begin)
        .nth(1)
        .and_then(|s| s.split(end).next())
        .unwrap_or("")
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("tensor([") || l.parse::<f64>().is_ok())
        .map(str::to_string)
        .collect()
}

fn value(line: &str) -> f64 {
    line.trim_start_matches("tensor([")
        .split([']', ','])
        .next()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .unwrap_or_else(|| panic!("no value in {line:?}"))
}

fn losses(o: &Out) -> Vec<String> {
    let l = section(&o.stdout, "LOSS_STREAM_BEGIN", "LOSS_STREAM_END");
    assert_eq!(l.len(), 8, "8 micro-batch losses expected:\n{}", o.stdout);
    for x in &l {
        assert!(value(x).is_finite(), "non-finite loss {x}");
    }
    l
}

fn weights(o: &Out) -> Vec<String> {
    let w = section(&o.stdout, "WEIGHTS_BEGIN", "WEIGHTS_END");
    assert_eq!(w.len(), 5, "5 weight sums expected:\n{}", o.stdout);
    w
}

/// The `[mxfp8]` counter line: name -> value.
fn mx_counts(o: &Out) -> std::collections::HashMap<String, u64> {
    let line = o
        .stderr
        .lines()
        .find(|l| l.starts_with("[mxfp8] fwd="))
        .unwrap_or_else(|| panic!("no [mxfp8] counter line:\n{}", o.stderr));
    // `fwd=1 dgrad=2 ... weight-images quantized=3 reused=4 lt issued=5 tuned=6 declined=7`
    let mut out = std::collections::HashMap::new();
    let mut prefix = "";
    for tok in line.trim_start_matches("[mxfp8] ").split_whitespace() {
        match tok.split_once('=') {
            Some((k, v)) => {
                out.insert(
                    format!("{prefix}{k}"),
                    v.parse().unwrap_or_else(|_| panic!("{line}")),
                );
            }
            None => {
                prefix = if tok == "weight-images" {
                    "img-"
                } else {
                    "lt-"
                }
            }
        }
    }
    out
}

#[test]
#[ignore = "requires CUDA GPU"]
fn every_projection_gemm_runs_mxfp8_and_stays_near_bf16() {
    let mx = run("mx", Mx::Key, false);
    let c = mx_counts(&mx);
    eprintln!("[mxfp8_gemm_gate] counts: {c:?}");
    // 8 micro-batches x 2 blocks x 7 projections.
    assert_eq!(c["fwd"], 112, "{c:?}");
    assert_eq!(c["wgrad"], 112, "{c:?}");
    assert_eq!(c["dgrad"] + c["dgrad-acc"], 112, "{c:?}");
    assert_eq!(c["declined"], 0, "{c:?}");
    assert_eq!(c["lt-declined"], 0, "{c:?}");
    assert!(
        c["img-reused"] > 0,
        "the weight images were never reused: {c:?}"
    );
    assert!(
        mx.stderr.contains("[mxfp8]") && mx.stderr.contains("lowered MXFP8"),
        "no compile-time [mxfp8] line:\n{}",
        mx.stderr
    );

    assert!(
        mx.stderr.contains("[nsl-matmul] projection GEMMs: MXFP8"),
        "no runtime declaration banner:\n{}",
        mx.stderr
    );

    let bf = run("bf16", Mx::Off, false);
    assert!(
        !bf.stderr.contains("projection GEMMs: MXFP8"),
        "the bf16 run declared MXFP8:\n{}",
        bf.stderr
    );
    let cb = mx_counts(&bf);
    assert_eq!(
        cb["fwd"] + cb["dgrad"] + cb["dgrad-acc"] + cb["wgrad"],
        0,
        "bf16 run took MXFP8: {cb:?}"
    );
    let (lm, lb) = (losses(&mx), losses(&bf));
    let mut worst = 0f64;
    for (a, b) in lm.iter().zip(&lb) {
        let (a, b) = (value(a), value(b));
        worst = worst.max((a - b).abs() / b.abs());
    }
    eprintln!("[mxfp8_gemm_gate] worst relative loss difference vs bf16: {worst:e}");
    assert!(
        worst < 0.05,
        "MXFP8 losses drift {worst:e} from bf16:\n{lm:?}\n{lb:?}"
    );
}

#[test]
#[ignore = "requires CUDA GPU"]
fn mxfp8_training_is_bit_reproducible_under_deterministic() {
    let (a, b) = (run("det_a", Mx::Key, true), run("det_b", Mx::Key, true));
    assert_eq!(
        losses(&a),
        losses(&b),
        "loss streams differ between two --deterministic runs"
    );
    assert_eq!(
        weights(&a),
        weights(&b),
        "trained weights differ between two --deterministic runs"
    );
    let c = mx_counts(&a);
    assert_eq!(c["declined"], 0, "{c:?}");
    assert_eq!(c["fwd"], 112, "{c:?}");
    // The build variable compiles the same program as the key.
    let e = run("det_env", Mx::Env, true);
    assert_eq!(
        losses(&a),
        losses(&e),
        "the key and NSL_MXFP8_GEMMS=1 train different loss streams"
    );
    assert_eq!(
        weights(&a),
        weights(&e),
        "the key and NSL_MXFP8_GEMMS=1 train different weights"
    );
    assert_eq!(
        mx_counts(&e),
        c,
        "the key and the variable ran different GEMMs"
    );
    // Quantizing less often writes the same bytes: a weight's two images
    // from one read (`NSL_MX_DUAL_QUANT`), and a value several GEMMs read
    // quantized once for all of them, both operands from one read
    // (`NSL_MX_SHARED_QUANT`). The same run with both off trains the same
    // bits, runs the same GEMMs and quantizes as many weight images.
    assert!(c["img-paired"] > 0, "no weight image was paired: {c:?}");
    assert!(c["shared-made"] > 0, "no operand was shared: {c:?}");
    assert!(
        c["shared-used"] > c["shared-made"],
        "a shared operand served one read or none: {c:?}"
    );
    assert_eq!(
        c["shared-missed"], 0,
        "a shared operand did not fit its read: {c:?}"
    );
    let u = run_with(
        "det_plain",
        Mx::Key,
        true,
        &[("NSL_MX_DUAL_QUANT", "0"), ("NSL_MX_SHARED_QUANT", "0")],
    );
    assert_eq!(
        losses(&a),
        losses(&u),
        "quantizing once changed the loss stream"
    );
    assert_eq!(
        weights(&a),
        weights(&u),
        "quantizing once changed the trained weights"
    );
    let cu = mx_counts(&u);
    for k in ["img-paired", "shared-made", "shared-used", "shared-missed"] {
        assert_eq!(cu[k], 0, "{k} with both switches off: {cu:?}");
    }
    for k in [
        "fwd",
        "dgrad",
        "dgrad-acc",
        "wgrad",
        "declined",
        "img-quantized",
    ] {
        assert_eq!(c[k], cu[k], "{k}: {c:?} vs plain {cu:?}");
    }
    assert_eq!(
        c["img-reused"],
        cu["img-reused"] + c["img-paired"],
        "every paired image is one reuse that would have been a quantization"
    );
}

// ---------------------------------------------------------------------------
// CPU builds
// ---------------------------------------------------------------------------

struct Built {
    ok: bool,
    out: String,
    /// The object file's bytes (empty when the build failed).
    obj: Vec<u8>,
}

/// `nsl build --emit-obj` of `src` on the production flag line.
fn build(tag: &str, src: &str, env: &[(&str, &str)]) -> Built {
    let root = repo_root();
    let tmp = tmp_dir(tag);
    let prog = tmp.join("p.nsl");
    let obj = tmp.join("p.o");
    std::fs::write(&prog, src).unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_nsl"));
    cmd.arg("build")
        .args(PROD)
        .arg(&prog)
        .args(["--emit-obj", "-o"])
        .arg(&obj)
        .current_dir(&tmp)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .env_remove("NSL_MX_SHARED_QUANT")
        .env_remove("NSL_MXFP8_GEMMS")
        .env_remove("NSL_MATMUL_BF16");
    for (k, v) in env {
        cmd.env(k, v);
    }
    let o = cmd.output().expect("spawn nsl build");
    let out = format!(
        "{}\n{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    // A program that imports modules gets one object per module in a
    // scratch directory, each path printed (`-o` does not apply); read them
    // all, then remove that directory.
    let written: Vec<std::path::PathBuf> = out
        .lines()
        .filter_map(|l| l.trim().strip_prefix("Wrote "))
        .map(|p| std::path::PathBuf::from(p.trim()))
        .filter(|p| p.extension().is_some_and(|e| e == "o"))
        .collect();
    let mut bytes = std::fs::read(&obj).unwrap_or_default();
    for p in &written {
        bytes.extend(std::fs::read(p).unwrap_or_default());
    }
    if let Some(dir) = written.first().and_then(|p| p.parent())
        && dir
            .file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with("nsl_build_"))
    {
        let _ = std::fs::remove_dir_all(dir);
    }
    let _ = std::fs::remove_dir_all(&tmp);
    if o.status.success() {
        assert!(
            !bytes.is_empty(),
            "{tag}: the build wrote no object:\n{out}"
        );
    }
    Built {
        ok: o.status.success(),
        out,
        obj: bytes,
    }
}

fn has(hay: &[u8], needle: &str) -> bool {
    hay.windows(needle.len()).any(|w| w == needle.as_bytes())
}

/// The compile-time `[mxfp8] N parameter GEMM(s) ...` count, if printed.
fn planned(out: &str) -> Option<u64> {
    out.lines()
        .find_map(|l| l.split("[mxfp8] ").nth(1))
        .and_then(|rest| rest.split_once(" parameter GEMM(s)"))
        .map(|(n, _)| n.trim().parse().unwrap_or_else(|_| panic!("{out}")))
}

#[test]
fn the_key_plans_every_projection_mxfp8_and_records_it() {
    let key = build("plan_key", &source(KEY), &[]);
    assert!(key.ok, "gemm_dtype=\"mxfp8\" build failed:\n{}", key.out);
    // 2 blocks x 7 projections, forward and input gradient.
    assert_eq!(planned(&key.out), Some(28), "{}", key.out);
    // Per block, the forward shares q/k/v's input (3 reads) and gate/up's (2);
    // the backward shares every projection's output gradient (input and
    // weight gradient) and those two inputs again (weight gradients).
    let shared: Vec<&str> = key
        .out
        .lines()
        .filter(|l| l.contains("[mxfp8] shared operands:"))
        .collect();
    assert!(
        shared
            .iter()
            .any(|l| l.contains("2 value(s) quantized once for 5 GEMM operand reads"))
            && shared
                .iter()
                .any(|l| l.contains("18 value(s) quantized once for 38 GEMM operand reads")),
        "{shared:?}"
    );
    let unshared = build(
        "plan_unshared",
        &source(KEY),
        &[("NSL_MX_SHARED_QUANT", "0")],
    );
    assert!(unshared.ok, "{}", unshared.out);
    assert!(
        !unshared.out.contains("shared operands"),
        "NSL_MX_SHARED_QUANT=0 still shared:\n{}",
        unshared.out
    );
    // (Every object declares the whole runtime ABI, so whether `main` calls
    // `nsl_set_gemm_dtype` is checked by its banner in the GPU run.)
    assert!(
        has(&key.obj, ",gemm=mxfp8"),
        "the fingerprint does not record MXFP8"
    );

    let env = build("plan_env", &source(""), &[("NSL_MXFP8_GEMMS", "1")]);
    assert!(env.ok, "NSL_MXFP8_GEMMS=1 build failed:\n{}", env.out);
    assert_eq!(planned(&env.out), Some(28), "{}", env.out);
    assert!(
        has(&env.obj, ",gemm=mxfp8"),
        "the variable's fingerprint does not record MXFP8"
    );

    for (tag, header) in [
        ("plan_bf16", ""),
        ("plan_bf16_key", r#", gemm_dtype="bf16""#),
    ] {
        let bf = build(tag, &source(header), &[]);
        assert!(bf.ok, "{tag} failed:\n{}", bf.out);
        assert_eq!(planned(&bf.out), None, "{tag}: {}", bf.out);
        // `,gemm=`: the fingerprint also has `lce_gemm=`.
        assert!(
            !has(&bf.obj, ",gemm="),
            "{tag}: a bf16 build records a GEMM format"
        );
    }
}

#[test]
fn gemm_dtype_refusals_are_compile_errors() {
    let expect = |b: Built, needle: &str, what: &str| {
        assert!(!b.ok, "{what} built:\n{}", b.out);
        assert!(
            b.out.contains(needle),
            "{what}: expected `{needle}` in:\n{}",
            b.out
        );
    };
    let f32_step = |header: &str| source(header).replace(r#", precision="bf16""#, "");
    expect(
        build("no_precision", &f32_step(KEY), &[]),
        "gemm_dtype=\"mxfp8\" requires precision=\"bf16\"",
        "the key on an f32 step",
    );
    expect(
        build(
            "no_precision_bf16",
            &f32_step(r#", gemm_dtype="bf16""#),
            &[],
        ),
        "gemm_dtype=\"bf16\" requires precision=\"bf16\"",
        "gemm_dtype=\"bf16\" on an f32 step",
    );
    expect(
        build(
            "no_precision_env",
            &f32_step(""),
            &[("NSL_MXFP8_GEMMS", "1")],
        ),
        "NSL_MXFP8_GEMMS=1 requires precision=\"bf16\"",
        "the variable on an f32 step",
    );
    expect(
        build(
            "contradiction",
            &source(r#", gemm_dtype="bf16""#),
            &[("NSL_MXFP8_GEMMS", "1")],
        ),
        "NSL_MXFP8_GEMMS=1 is set, but this train block says gemm_dtype=\"bf16\"",
        "the variable against gemm_dtype=\"bf16\"",
    );
    // param_dtype="bf16-split" composes with MXFP8 (key and env), and
    // gemm_dtype="fp8" / "nvfp4" are valid low-precision formats under
    // precision="bf16".
    for (tag, header, env_vars, fp) in [
        (
            "split_mxfp8",
            r#", param_dtype="bf16-split", gemm_dtype="mxfp8""#,
            &[][..],
            ",gemm=mxfp8",
        ),
        (
            "split_env_mxfp8",
            r#", param_dtype="bf16-split""#,
            &[("NSL_MXFP8_GEMMS", "1")][..],
            ",gemm=mxfp8",
        ),
        ("plan_fp8", r#", gemm_dtype="fp8""#, &[][..], ",gemm=fp8"),
        ("plan_nvfp4", r#", gemm_dtype="nvfp4""#, &[][..], ",gemm=nvfp4"),
    ] {
        let built = build(tag, &source(header), env_vars);
        assert!(built.ok, "{tag} failed:\n{}", built.out);
        assert_eq!(planned(&built.out), Some(28), "{tag}: {}", built.out);
        assert!(
            has(&built.obj, fp),
            "{tag}: fingerprint missing `{fp}`"
        );
    }
    expect(
        build("bad_value", &source(r#", gemm_dtype="int2""#), &[]),
        "train 'gemm_dtype' must be \"bf16\", \"fp8\", \"mxfp8\", or \"nvfp4\"",
        "gemm_dtype=\"int2\"",
    );
    // Two train blocks that disagree: the format is recorded per program.
    let one = source(KEY);
    let header = format!("train(model=m, epochs=1, grad_accumulation=2, precision=\"bf16\"{KEY}):");
    let start = one.find(&header).expect("train header");
    let end = one.find("print(\"LOSS_STREAM_END\")").expect("stream end");
    let second = one[start..end].replace(KEY, "");
    let two = one.replacen(
        "print(\"LOSS_STREAM_END\")",
        &format!("{second}print(\"LOSS_STREAM_END\")"),
        1,
    );
    expect(
        build("disagree", &two, &[]),
        "one train block runs its projection GEMMs in MXFP8 and another in bf16",
        "two blocks that disagree",
    );
    // A train block inside a function compiles before the program-level
    // resolution and runs f32 storage (a nested `precision="bf16"` is
    // refused): under a program that records MXFP8 it is refused, because it
    // would train other arithmetic under that record.
    let nested_block: String = format!(
        "let m = Probe()\n{}",
        second.replace(r#", precision="bf16""#, "")
    )
    .lines()
    .map(|l| {
        if l.is_empty() {
            String::new()
        } else {
            format!("    {l}")
        }
    })
    .collect::<Vec<_>>()
    .join("\n");
    let nested = one.replacen(
        "print(\"LOSS_STREAM_END\")",
        &format!("fn more_training():\n{nested_block}\n\nprint(\"LOSS_STREAM_END\")"),
        1,
    );
    // The same program without the key builds: the refusal is about MXFP8.
    let nested_bf16 = nested.replace(KEY, "");
    assert_ne!(nested_bf16, nested, "fixture edit did not apply");
    let ok = build("nested_bf16", &nested_bf16, &[]);
    assert!(
        ok.ok,
        "the nested-block program without MXFP8 failed:\n{}",
        ok.out
    );
    expect(
        build("nested", &nested, &[]),
        "and it also has a train block inside a function, or a distill block, which cannot",
        "a function's train block without the key",
    );
}
