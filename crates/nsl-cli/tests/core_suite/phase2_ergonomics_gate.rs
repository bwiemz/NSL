use std::path::PathBuf;
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn run_nsl(tag: &str, src: &str, args: &[&str]) -> (Option<i32>, String, String) {
    let root = repo_root();
    let tmp = std::env::temp_dir().join(format!(
        "nsl_p2_erg_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create temp dir");
    let prog = tmp.join("prog.nsl");
    std::fs::write(&prog, src).expect("write prog");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_nsl"));
    cmd.args(args)
        .arg(&prog)
        .current_dir(&tmp)
        .env("NSL_STDLIB_PATH", root.join("stdlib"));
    let out = cmd.output().expect("spawn nsl");
    let res = (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).to_string(),
        String::from_utf8_lossy(&out.stderr).to_string(),
    );
    let _ = std::fs::remove_dir_all(&tmp);
    res
}

#[test]
fn header_optimizer_adamw_and_return_loss_builds_and_runs() {
    let src = r#"
model Tiny:
    param w: Tensor<[2, 2], f32> = ones([2, 2])

    fn forward(self, x: Tensor<[2, 2], f32>) -> Tensor<[2, 2], f32>:
        return x @ self.w

let m = Tiny()
let x = ones([2, 2])
let y = zeros([2, 2])

train(model: m, optimizer: AdamW(lr: 0.01, wd: 0.01), epochs: 2):
    step(batch):
        let pred = m.forward(x)
        let d = pred - y
        return mean(d * d)

print("HEADER_OPTIM_OK")
"#;
    let (code, stdout, stderr) = run_nsl("header_opt_source_ad", src, &["run", "--source-ad"]);
    assert_eq!(code, Some(0), "nsl run --source-ad failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(
        stdout.contains("HEADER_OPTIM_OK"),
        "missing marker:\nstdout:\n{stdout}"
    );

    let (code2, stdout2, stderr2) = run_nsl("header_opt_tape", src, &["run"]);
    assert_eq!(code2, Some(0), "nsl run failed:\nstdout:\n{stdout2}\nstderr:\n{stderr2}");
    assert!(
        stdout2.contains("HEADER_OPTIM_OK"),
        "missing marker:\nstdout:\n{stdout2}"
    );
}

#[test]
fn fail_value_error_catch_coalesce_propagate_round_trip() {
    let src = r#"
fn parse_dim(raw: str) -> int fails { ValueError }:
    if raw == "":
        fail ValueError("empty dimension")
    return 64

fn doubled_dim(raw: str) -> int fails { ValueError }:
    let d = parse_dim(raw)?
    return d * 2

fn maybe_dim(raw: str) -> int fails { ValueError }:
    return parse_dim(raw)

let a = parse_dim("") catch {
    ValueError { ... } => 16
    _ => 0
}
let b = doubled_dim("") catch {
    ValueError(msg) => len(msg)
    _ => 0
}
let c = doubled_dim("ok") catch {
    _ => 0
}
let d = maybe_dim("") ?? 32
let e = maybe_dim("ok") ?? 32
print(a, b, c, d, e)
"#;
    let (code, stdout, stderr) = run_nsl("fail_catch", src, &["run"]);
    assert_eq!(code, Some(0), "nsl run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert_eq!(stdout.trim(), "16 15 128 32 64");

    // Uncaught fail must abort with non-zero exit code.
    let uncaught_src = r#"
fn parse_dim(raw: str) -> int fails { ValueError }:
    fail ValueError("boom")

print(parse_dim(""))
"#;
    let (code_uncaught, _stdout_u, stderr_u) = run_nsl("fail_uncaught", uncaught_src, &["run"]);
    assert_ne!(code_uncaught, Some(0), "uncaught fail must exit non-zero");
    assert!(
        stderr_u.contains("ValueError") && stderr_u.contains("boom"),
        "uncaught error message should mention ValueError + boom, got:\n{stderr_u}"
    );
}

#[test]
fn format_json_always_valid_json_on_check_and_test() {
    let root = repo_root();
    let tmp = std::env::temp_dir().join(format!("nsl_p2_json_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create temp dir");

    // 1. Clean 0-error file checked TWICE (uncached + cached incremental fast-path).
    let clean_file = tmp.join("clean.nsl");
    std::fs::write(
        &clean_file,
        "fn add(a: int, b: int) -> int:\n    return a + b\n",
    )
    .unwrap();
    for pass in ["fresh", "cached"] {
        let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
            .args(["check", "--format=json"])
            .arg(&clean_file)
            .current_dir(&tmp)
            .env("NSL_STDLIB_PATH", root.join("stdlib"))
            .output()
            .expect("spawn nsl check");
        assert!(out.status.success(), "{pass}: check failed: {:?}", out);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let v: serde_json::Value = serde_json::from_str(stdout.trim())
            .unwrap_or_else(|e| panic!("{pass}: stdout is not valid JSON ({e}):\n{stdout}"));
        assert_eq!(v["ok"], serde_json::json!(true), "{pass}: {v}");
        assert_eq!(v["diagnostics"], serde_json::json!([]), "{pass}: {v}");
    }

    // 2. Failing check emits valid single JSON object.
    let err_file = tmp.join("err.nsl");
    std::fs::write(&err_file, "let x: int = \"bad\"\n").unwrap();
    let out_err = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["check", "--format=json"])
        .arg(&err_file)
        .current_dir(&tmp)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl check err");
    assert!(!out_err.status.success(), "broken file must exit non-zero");
    let stdout_err = String::from_utf8_lossy(&out_err.stdout);
    let ve: serde_json::Value = serde_json::from_str(stdout_err.trim())
        .unwrap_or_else(|e| panic!("err check stdout is not valid JSON ({e}):\n{stdout_err}"));
    assert_eq!(ve["ok"], serde_json::json!(false), "{ve}");
    assert!(!ve["diagnostics"].as_array().unwrap().is_empty(), "{ve}");

    // 3. `nsl test --format=json` emits valid single JSON object on pass & 0-match (exit 2).
    let test_file = tmp.join("t.nsl");
    std::fs::write(
        &test_file,
        "@test\nfn t_ok():\n    assert_eq(1 + 1, 2)\n",
    )
    .unwrap();
    let out_test = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["test", "--format=json"])
        .arg(&test_file)
        .current_dir(&tmp)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl test");
    assert!(out_test.status.success(), "nsl test failed: {:?}", out_test);
    let stdout_test = String::from_utf8_lossy(&out_test.stdout);
    let vt: serde_json::Value = serde_json::from_str(stdout_test.trim())
        .unwrap_or_else(|e| panic!("test stdout is not valid JSON ({e}):\n{stdout_test}"));
    assert_eq!(vt["ok"], serde_json::json!(true), "{vt}");
    assert_eq!(vt["passed"], serde_json::json!(1), "{vt}");

    let out_nomatch = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["test", "--format=json", "--filter", "does_not_exist"])
        .arg(&test_file)
        .current_dir(&tmp)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl test nomatch");
    assert_eq!(out_nomatch.status.code(), Some(2));
    let stdout_nm = String::from_utf8_lossy(&out_nomatch.stdout);
    let vnm: serde_json::Value = serde_json::from_str(stdout_nm.trim())
        .unwrap_or_else(|e| panic!("test nomatch stdout is not valid JSON ({e}):\n{stdout_nm}"));
    assert_eq!(vnm["matched"], serde_json::json!(0), "{vnm}");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn tensor_free_functions_and_runtime_safetensors_paths_build_and_run() {
    let src = r#"
model Tiny:
    param w: Tensor<[2, 2], f32> = ones([2, 2])

fn test_shapes(x: Tensor<[2, 4], f32>) -> Tensor<[2, 4], f32>:
    let r = reshape(x, [4, 2])
    let t = transpose(r, 0, 1)
    let s = slice(t, 1, 0, 2)
    let u = unsqueeze(s, 0)
    let z = squeeze(u, 0)
    let z2 = z.unsqueeze(0).squeeze(0)
    let c = cat([z2, z2], 0)
    let k = stack([z2, z2], 0)
    let out = k.reshape([2, 4])
    return c.slice(0, 0, 2).reshape([2, 2]).reshape([1, 4]).expand([2, 4]) + out * 0.0

fn test_io(base: str, m: Tiny) -> float needs { Fs, Mutation } fails { IoError }:
    let path = base + "/weights.safetensors"
    let ckpt = base + "/model.nslm"
    let d = {"w": ones([2, 2]) * 3.0}
    save_safetensors(d, path)
    let loaded = load_safetensors(path, 0)
    model_save(m, ckpt)
    model_load(m, ckpt)
    return float(sum(loaded["w"]).item() + sum(m.w).item())

fn run_all() -> void needs { Fs, Io, Mutation } fails { IoError }:
    let y = test_shapes(ones([2, 4]))
    let m = Tiny()
    let total = test_io(".", m)?
    print(y.shape, total)

run_all() catch {
    _ => print("ERR")
}
"#;
    let (code, stdout, stderr) = run_nsl("shapes_io", src, &["run"]);
    assert_eq!(code, Some(0), "nsl run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(
        stdout.contains("[2, 4]") && stdout.contains("16"),
        "unexpected output:\nstdout:\n{stdout}"
    );
}

#[test]
fn all_guide_and_skill_code_blocks_parse_and_check_clean() {
    let root = repo_root();
    let mut sources: Vec<(String, String)> = Vec::new();
    let skill_path = root.join("SKILL.md");
    sources.push((
        "SKILL.md".to_string(),
        std::fs::read_to_string(&skill_path).expect("read SKILL.md"),
    ));
    let guides_dir = root.join("crates/nsl-cli/src/guides");
    for entry in std::fs::read_dir(&guides_dir).expect("read guides dir") {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) == Some("md") {
            sources.push((
                path.file_name().unwrap().to_string_lossy().into_owned(),
                std::fs::read_to_string(&path).expect("read guide"),
            ));
        }
    }

    let tmp = std::env::temp_dir().join(format!("nsl_guide_check_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create temp dir");

    let mut checked = 0usize;
    for (name, md) in sources {
        let mut lines = md.lines();
        let mut block_idx = 0usize;
        while let Some(line) = lines.next() {
            if line.trim() == "```nsl" {
                block_idx += 1;
                let mut code = String::new();
                for inner in &mut lines {
                    if inner.trim() == "```" {
                        break;
                    }
                    code.push_str(inner);
                    code.push('\n');
                }
                let file = tmp.join(format!("{name}_{block_idx}.nsl"));
                std::fs::write(&file, &code).unwrap();
                let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
                    .args(["check", "--format=json"])
                    .arg(&file)
                    .current_dir(&tmp)
                    .env("NSL_STDLIB_PATH", root.join("stdlib"))
                    .output()
                    .expect("spawn nsl check");
                let stdout = String::from_utf8_lossy(&out.stdout);
                let stderr = String::from_utf8_lossy(&out.stderr);
                assert!(
                    out.status.success(),
                    "code block #{block_idx} in {name} failed `nsl check`:\n--- CODE ---\n{code}\n--- STDOUT ---\n{stdout}\n--- STDERR ---\n{stderr}"
                );
                checked += 1;
            }
        }
    }

    let _ = std::fs::remove_dir_all(&tmp);
    assert!(checked >= 8, "expected at least 8 guide/skill code blocks, checked {checked}");
}

#[test]
fn header_optimizer_adamw_callbacks_without_import_or_scheduler_runs() {
    let src = r#"
model Tiny:
    param w: Tensor<[2, 2], f32> = ones([2, 2])

    fn forward(self, x: Tensor<[2, 2], f32>) -> Tensor<[2, 2], f32>:
        return x @ self.w

fn main() needs { Io, Mutation, Grad }:
    let m = Tiny()
    let x = ones([2, 2])
    let y = zeros([2, 2])
    train(model: m, optimizer: AdamW(lr: 0.05, wd: 0.0), epochs: 3):
        step(batch):
            let pred = m.forward(x)
            let diff = pred - y
            return mean(diff * diff)
        callbacks:
            on_step(step, loss):
                let loss_val = loss.item()
                print(step, loss_val)
"#;
    let (code, stdout, stderr) = run_nsl("header_opt_cb_no_sched", src, &["run"]);
    assert_eq!(code, Some(0), "nsl run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 3, "expected 3 callback step lines:\n{stdout}");
    assert!(lines[0].starts_with("1 "), "expected step 1, got {:?}", lines[0]);
    assert!(lines[2].starts_with("3 "), "expected step 3, got {:?}", lines[2]);
}

#[test]
fn assert_statement_call_and_assert_close_tol_and_fmt() {
    let src = r#"
let x = 5
assert x > 0
assert x == 5, "x must be 5"
assert(x < 10, "x under 10")
assert_eq(x, 5)
let a = ones([2, 2])
let b = ones([2, 2]) + 1e-6
assert_close(a, b, 1e-4)
assert_close(a, b)
assert_close(a, b, 1e-4, 1e-4)
print("ASSERT_OK")
"#;
    let (code, stdout, stderr) = run_nsl("assert_stmt", src, &["run"]);
    assert_eq!(code, Some(0), "nsl run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(stdout.contains("ASSERT_OK"), "missing marker:\n{stdout}");

    // Verify `nsl fmt` formats statement-form `assert` cleanly without breaking syntax.
    let root = repo_root();
    let tmp = std::env::temp_dir().join(format!("nsl_fmt_assert_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let file = tmp.join("fmt_assert.nsl");
    std::fs::write(&file, "let x=5\nassert x>0\nassert x==5, 'ok'\n").unwrap();
    let fmt_out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["fmt"])
        .arg(&file)
        .current_dir(&tmp)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl fmt");
    assert!(fmt_out.status.success(), "nsl fmt failed: {:?}", fmt_out);
    let formatted = std::fs::read_to_string(&file).unwrap();
    assert_eq!(formatted, "let x = 5\nassert x > 0\nassert x == 5, \"ok\"\n");
    let chk = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["check", "--format=json"])
        .arg(&file)
        .current_dir(&tmp)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl check");
    assert!(chk.status.success(), "formatted assert file failed check: {:?}", chk);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn matmul_and_all_pure_builtins_check_and_run() {
    let src = r#"
fn main():
    let a = ones([2, 3])
    let b = full([3, 4], 2.0)
    let c = matmul(a, b)
    assert_close(c, a @ b, 1e-5)

    let z = zeros([2, 2])
    let e = empty([2, 2])
    let r = rand([2, 2])
    let rn = randn([2, 2])
    let ar = arange(0, 4, 1)
    assert_eq(ar.shape[0], 4)

    let s = sum(c)
    let m = mean(c)
    let mx = max(c)
    let mn = min(c)
    let am = argmax(c, 1)
    assert_eq(am.shape[0], 2)

    let r1 = reshape(c, [4, 2])
    let t1 = transpose(r1, 0, 1)
    let sl = slice(t1, 1, 0, 2)
    let u1 = unsqueeze(sl, 0)
    let sq = squeeze(u1, 0)
    let cg = contiguous(sq)
    let ct = cat([cg, cg], 0)
    let st = stack([cg, cg], 0)
    assert_eq(ct.shape[0], 4)
    assert_eq(st.shape[0], 2)

    let act = relu(gelu(silu(sigmoid(tanh(c)))))
    let sm = softmax(act, 1)
    let lsm = log_softmax(act, 1)

    let w = ones([4])
    let bias = zeros([4])
    let ln = layernorm(c, w, bias, 1e-5)
    let rnrm = rmsnorm(ln, w, 1e-5)
    let table = ones([8, 4])
    let ids = tensor([0, 1])
    let emb = embedding_lookup(table, ids)
    assert_eq(emb.shape[1], 4)

    let mth = clamp(abs(sign(sin(cos(sqrt(exp(log(rnrm + 2.0))))))), -1.0, 1.0)
    let t0 = clock()
    assert t0 >= 0.0
    assert_eq(len([1, 2, 3]), 3)
    let total = 0
    for i in range(0, 3):
        total += i
    assert_eq(total, 3)
    print("BUILTINS_OK", s.item(), m.item(), mx.item(), mn.item(), sm.shape, lsm.shape, mth.shape, z.shape, e.shape, r.shape, rn.shape)
"#;
    let (code, stdout, stderr) = run_nsl("all_builtins", src, &["run"]);
    assert_eq!(code, Some(0), "nsl run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(stdout.contains("BUILTINS_OK"), "missing marker:\n{stdout}");
}

#[test]
fn imported_rmsnorm_in_fn_main_needs_io_is_pure() {
    let src = r#"
from nsl.nn.norms import RMSNorm

fn main() needs { Io }:
    let norm = RMSNorm(8)
    let x = ones([2, 8])
    let y = norm.forward(x)
    print("RMS_OK", y.shape)
"#;
    let (chk_code, chk_out, chk_err) = run_nsl("rms_io_check", src, &["check", "--format=json"]);
    assert_eq!(chk_code, Some(0), "nsl check failed:\nstdout:\n{chk_out}\nstderr:\n{chk_err}");

    let (code, stdout, stderr) = run_nsl("rms_io_run", src, &["run"]);
    assert_eq!(code, Some(0), "nsl run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(stdout.contains("RMS_OK") && stdout.contains("[2, 8]"), "unexpected output:\n{stdout}");
}

#[test]
fn grad_block_trailing_expr_consistency() {
    let valid = r#"
fn step_grad(x: Tensor<[2, 4], f32>, w: Tensor<[4, 4], f32>) -> Tensor<[4, 4], f32> needs { Grad }:
    let (loss, dw) = grad(w):
        let y = x @ w
        sum(y * y)
    return dw

let g = step_grad(ones([2, 4]), ones([4, 4]))
print("GRAD_OK", g.shape, g.sum().item())
"#;
    let (code, stdout, stderr) = run_nsl("grad_valid", valid, &["run"]);
    assert_eq!(code, Some(0), "valid grad run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(stdout.contains("GRAD_OK") && stdout.contains("[4, 4]"), "unexpected:\n{stdout}");

    let bad_let = r#"
fn bad_grad(x: Tensor<[2, 4], f32>, w: Tensor<[4, 4], f32>) -> Tensor<[4, 4], f32> needs { Grad }:
    let (loss, dw) = grad(w):
        let y = x @ w
        let loss = sum(y * y)
    return dw
"#;
    let (chk_code, chk_out, _chk_err) = run_nsl("grad_bad_let", bad_let, &["check", "--format=json"]);
    assert_ne!(chk_code, Some(0), "grad ending in `let` must fail `nsl check`");
    assert!(chk_out.contains("E0211"), "expected E0211 diagnostic:\n{chk_out}");
}

#[test]
fn nsl_test_imported_rmsnorm_model_and_methods() {
    let src = r#"
from nsl.nn.norms import RMSNorm

@test
fn test_rmsnorm_forward():
    let norm = RMSNorm(4)
    let x = ones([2, 4])
    let y = norm.forward(x)
    assert_eq(y.shape[0], 2)
    assert_eq(y.shape[1], 4)
    assert_close(y, ones([2, 4]), 1e-4)
"#;
    let (code, stdout, stderr) = run_nsl("test_rmsnorm", src, &["test", "--format=json"]);
    assert_eq!(code, Some(0), "nsl test --format=json failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    let v: serde_json::Value = serde_json::from_str(stdout.trim())
        .unwrap_or_else(|e| panic!("nsl test json parse error ({e}):\n{stdout}"));
    assert_eq!(v["ok"], serde_json::json!(true), "{v}");
    assert_eq!(v["passed"], serde_json::json!(1), "{v}");
}
