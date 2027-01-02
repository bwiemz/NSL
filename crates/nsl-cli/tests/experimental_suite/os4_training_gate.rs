//! End-to-end certification gate for `train(..., precision="bf16", param_dtype="os4")`
//! (`OS4-RHT4-PrecondQMC-v14` full-stack sub-4-bit training on Blackwell `sm_120a`).
//!
//! * **CPU checks (always run):**
//!   - `nsl check` succeeds cleanly on `models/coder50m/pretrain_os4.nsl`,
//!     `models/coder1b/pretrain_os4.nsl`, and `models/coder1b/pretrain_os4_nvfp4.nsl`.
//!   - Compile-time refusal when `param_dtype="os4"` is paired with `precision="f32"`
//!     or `.optim` `checkpoint_save`.
//! * **GPU checks (`#[ignore = "requires CUDA sm_120a GPU"]`):**
//!   - Path B (`gemm_dtype="mxfp8"`, AdamW): banner, `[os4]` non-zero counts,
//!     `declined=0`, finite decreasing loss, `PEAK_M_PARTIAL == 0`, VRAM savings
//!     vs BF16-split baseline, and `.nslm` `model_save` -> `model_load` roundtrip
//!     logit parity!
//!   - Path C (`gemm_dtype="nvfp4"`, AdamW): banner, `[os4]` non-zero counts,
//!     `declined=0`, finite loss.
//!   - `PrecondQMCMuonHybrid` (`Muon(...)` + `param_dtype="os4"`): `[os4]`
//!     non-zero counts, `declined=0`, finite loss.
//!   - Full-step `StepGraph` capture & replay (`grad_accumulation=1`):
//!     `[step-graph] captured full training step`, finite losses across warmup,
//!     capture, and replay steps, `declined=0`.

use std::collections::HashMap;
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

fn work_dir(tag: &str) -> PathBuf {
    let d = repo_root()
        .join("target")
        .join("os4_gate_tmp")
        .join(format!("{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

const PROD: &[&str] = &[
    "--source-ad",
    "--checkpoint-blocks",
    "--checkpoint-selective",
    "--fuse-rmsnorm-backward",
    "--fuse-wgrad-accum",
];

fn run_nsl(args: &[&str], cwd: &std::path::Path, extra_env: &[(&str, &str)]) -> (bool, String, String) {
    let root = repo_root();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_nsl"));
    cmd.args(args)
        .current_dir(cwd)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .env("NSL_BF16_LT_COUNTER", "1");
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("spawn nsl");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).to_string(),
        String::from_utf8_lossy(&out.stderr).to_string(),
    )
}

fn parse_os4_counts(stderr: &str) -> HashMap<String, u64> {
    let line = stderr
        .lines()
        .find(|l| l.starts_with("[os4] fwd="))
        .unwrap_or_else(|| panic!("missing [os4] counter line in stderr:\n{stderr}"));
    let mut out = HashMap::new();
    for tok in line.trim_start_matches("[os4] ").split_whitespace() {
        if let Some((k, v)) = tok.split_once('=') {
            out.insert(k.to_string(), v.parse().unwrap_or_else(|_| panic!("{line}")));
        }
    }
    out
}

fn parse_losses(stdout: &str) -> Vec<f64> {
    stdout
        .split("LOSS_STREAM_BEGIN")
        .nth(1)
        .and_then(|s| s.split("LOSS_STREAM_END").next())
        .unwrap_or("")
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("tensor([") || l.parse::<f64>().is_ok())
        .map(|l| {
            l.trim_start_matches("tensor([")
                .split([']', ','])
                .next()
                .unwrap()
                .trim()
                .parse::<f64>()
                .unwrap()
        })
        .collect()
}

fn parse_named_scalar(stdout: &str, key: &str) -> f64 {
    let mut lines = stdout.lines().map(str::trim);
    while let Some(l) = lines.next() {
        if l == key {
            let val_line = lines.next().unwrap_or_else(|| panic!("missing value after {key}:\n{stdout}"));
            return val_line
                .trim_start_matches("tensor([")
                .split([']', ','])
                .next()
                .unwrap()
                .trim()
                .parse::<f64>()
                .unwrap_or_else(|_| panic!("bad numeric line {val_line:?} for {key}"));
        }
    }
    panic!("key {key} not found in stdout:\n{stdout}");
}

fn mini_transformer_src(
    train_header: &str,
    optimizer_line: &str,
    ga: usize,
    n_batches: usize,
    save_and_reload: bool,
) -> String {
    let total_tokens = n_batches * 2 * 128;
    let tiles = total_tokens / 128;
    let reload_block = if save_and_reload {
        r#"
model_save(m, "os4_ckpt.nslm")
let m2 = Probe()
m2.to(cuda)
model_load(m2, "os4_ckpt.nslm")
let probe_ids = unit.reshape([1, 128]).expand([2, 128]).contiguous()
let l1 = m.forward_train(probe_ids, false)
let l2 = m2.forward_train(probe_ids, false)
let delta = l1 - l2
let diff = (delta * delta).sum()
print("CKPT_MAX_DIFF")
print(diff.item())
"#
    } else {
        ""
    };
    format!(
        r#"from nsl.nn.norms import RMSNorm
from nsl.nn.gqa import GroupedQueryAttention
from nsl.nn.losses import cross_entropy

model Block:
    param attn_norm: RMSNorm = RMSNorm(256)
    param attn: GroupedQueryAttention = GroupedQueryAttention(256, 4, 2, 64, 0.0, 128, 10000.0, 2)
    param ffn_norm: RMSNorm = RMSNorm(256)
    param w_gate: Tensor = randn([256, 512]) * full([1], 0.05)
    param w_up: Tensor = randn([256, 512]) * full([1], 0.05)
    param w_down: Tensor = randn([512, 256]) * full([1], 0.03)

    fn forward(self, x: Tensor, training: bool) -> Tensor:
        let h = x + self.attn.forward(self.attn_norm.forward(x), training)
        let n = self.ffn_norm.forward(h)
        return h + (silu(n @ self.w_gate) * (n @ self.w_up)) @ self.w_down

model Probe:
    param embed: Tensor = randn([1024, 256]) * full([1], 0.02)
    param blocks: [Block; 2] = Block()
    param norm: RMSNorm = RMSNorm(256)

    fn forward_train(self, input_ids: Tensor, training: bool) -> Tensor:
        let sh = input_ids.shape
        let b = sh[0]
        let s = sh[1]
        let emb = embedding_lookup(self.embed, input_ids.reshape([b * s]))
        let x = emb.reshape([b, s, 256])
        for block in self.blocks:
            x = block.forward(x, training)
        x = self.norm.forward(x)
        return x @ self.embed.transpose(0, 1)

let m = Probe()
m.to(cuda)

let unit = arange(128)
let tokens = unit.reshape([1, 128]).expand([{tiles}, 128]).contiguous().reshape([{total_tokens}])
let loader = DataLoader(tokens, batch_size=2, seq_len=128, shuffle=false, drop_last=true)

print("LOSS_STREAM_BEGIN")

@fused_lm_ce(enabled=true, vocab_size=1024, hidden_size=256, batch_size=2, seq_len=128)
train(model=m, epochs=1, grad_accumulation={ga}, grad_clip=1.0, {train_header}):
    optimizer: {optimizer_line}
    step(batch):
        let logits = m.forward_train(batch.input_ids, true)
        let loss = cross_entropy(logits.reshape([256, 1024]), batch.labels.reshape([256]))
    callbacks:
        on_step(step, loss):
            print(loss)

print("LOSS_STREAM_END")
print("PEAK_BYTES")
print(gpu_peak_bytes())
print("PEAK_WEIGHTS")
print(gpu_surface_at_peak_bytes(1))
print("PEAK_OPTIM_M")
print(gpu_surface_at_peak_bytes(2))
print("PEAK_OPTIM_V")
print(gpu_surface_at_peak_bytes(3))
print("PEAK_M_PARTIAL")
print(gpu_surface_at_peak_bytes(4))
{reload_block}
"#
    )
}

#[test]
fn os4_recipes_pass_nsl_check() {
    let root = repo_root();
    for (dir, file) in [
        ("models/coder50m", "pretrain_os4.nsl"),
        ("models/coder1b", "pretrain_os4.nsl"),
        ("models/coder1b", "pretrain_os4_nvfp4.nsl"),
    ] {
        let cwd = root.join(dir);
        let (ok, stdout, stderr) = run_nsl(&["check", file], &cwd, &[]);
        assert!(
            ok,
            "nsl check {dir}/{file} failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
    }
}

#[test]
fn os4_refuses_f32_precision_and_optim_sidecar_checkpoint() {
    let tmp = work_dir("refusal");
    let prog = tmp.join("bad_prec.nsl");
    let src = mini_transformer_src(
        r#"precision="f32", param_dtype="os4""#,
        "AdamW(lr=0.005, weight_decay=0.0, beta1=0.9, beta2=0.95, eps=1e-8)",
        2,
        4,
        false,
    );
    std::fs::write(&prog, &src).unwrap();
    let (ok, _out, err) = run_nsl(
        &["build", "--source-ad", prog.to_str().unwrap(), "-o", tmp.join("bad1").to_str().unwrap()],
        &tmp,
        &[],
    );
    assert!(!ok, "param_dtype=\"os4\" with precision=\"f32\" should fail loudly");
    assert!(
        err.contains("precision=\"bf16\"") || err.contains("os4"),
        "expected precision=\"bf16\" refusal, got:\n{err}"
    );

    let prog2 = tmp.join("bad_ckpt.nsl");
    let src2 = mini_transformer_src(
        r#"precision="bf16", param_dtype="os4", gemm_dtype="mxfp8", checkpoint_save="c.nslm", checkpoint_every=2"#,
        "AdamW(lr=0.005, weight_decay=0.0, beta1=0.9, beta2=0.95, eps=1e-8)",
        2,
        4,
        false,
    );
    std::fs::write(&prog2, &src2).unwrap();
    let (ok2, _out2, err2) = run_nsl(
        &["build", "--source-ad", prog2.to_str().unwrap(), "-o", tmp.join("bad2").to_str().unwrap()],
        &tmp,
        &[],
    );
    assert!(!ok2, "param_dtype=\"os4\" with checkpoint_save should fail loudly");
    assert!(
        err2.contains("model_save") || err2.contains(".optim"),
        "expected .optim sidecar refusal, got:\n{err2}"
    );

    // Defect #5: gemm_dtype="bf16" and "fp8" must be refused loudly with param_dtype="os4".
    for bad_gemm in ["bf16", "fp8"] {
        let p = tmp.join(format!("bad_gemm_{bad_gemm}.nsl"));
        let s = mini_transformer_src(
            &format!(r#"precision="bf16", param_dtype="os4", gemm_dtype="{bad_gemm}""#),
            "AdamW(lr=0.005, weight_decay=0.0, beta1=0.9, beta2=0.95, eps=1e-8)",
            2,
            4,
            false,
        );
        std::fs::write(&p, &s).unwrap();
        let (okg, _og, eg) = run_nsl(
            &["build", "--source-ad", p.to_str().unwrap(), "-o", tmp.join(format!("bg_{bad_gemm}")).to_str().unwrap()],
            &tmp,
            &[],
        );
        assert!(!okg, "param_dtype=\"os4\" + gemm_dtype=\"{bad_gemm}\" must fail loudly");
        assert!(
            eg.contains("mxfp8") && eg.contains("nvfp4"),
            "expected mxfp8/nvfp4 refusal for gemm_dtype=\"{bad_gemm}\", got:\n{eg}"
        );
    }

    // Defect #8: --optim-state-offload refusal names OS4 accurately (not .optim or bf16).
    let prog_off = tmp.join("bad_offload.nsl");
    let src_off = mini_transformer_src(
        r#"precision="bf16", param_dtype="os4", gemm_dtype="mxfp8""#,
        "AdamW(lr=0.005, weight_decay=0.0, beta1=0.9, beta2=0.95, eps=1e-8)",
        2,
        4,
        false,
    );
    std::fs::write(&prog_off, &src_off).unwrap();
    let (oko, _oo, eo) = run_nsl(
        &[
            "build",
            "--source-ad",
            "--optim-state-offload",
            prog_off.to_str().unwrap(),
            "-o",
            tmp.join("bad_off").to_str().unwrap(),
        ],
        &tmp,
        &[],
    );
    assert!(!oko, "param_dtype=\"os4\" + --optim-state-offload must fail loudly");
    assert!(
        eo.contains("--optim-state-offload") && eo.contains("OS4-RHT4-PrecondQMC-v14"),
        "expected accurate OS4 offload refusal, got:\n{eo}"
    );
    assert!(
        !eo.contains("bf16 parameters") && !eo.contains(".optim"),
        "stale refusal text leaked:\n{eo}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
#[ignore = "requires CUDA sm_120a GPU"]
fn os4_path_b_mxfp8_adamw_e2e_vram_and_checkpoint_parity() {
    let tmp = work_dir("path_b");
    let os4_prog = tmp.join("os4_b.nsl");
    let bf16_prog = tmp.join("bf16_ref.nsl");

    std::fs::write(
        &os4_prog,
        mini_transformer_src(
            r#"precision="bf16", param_dtype="os4", gemm_dtype="mxfp8""#,
            "AdamW(lr=0.005, weight_decay=0.01, beta1=0.9, beta2=0.95, eps=1e-8)",
            2,
            8,
            true,
        ),
    )
    .unwrap();
    std::fs::write(
        &bf16_prog,
        mini_transformer_src(
            r#"precision="bf16", param_dtype="bf16-split", gemm_dtype="mxfp8""#,
            "AdamW(lr=0.005, weight_decay=0.01, beta1=0.9, beta2=0.95, eps=1e-8)",
            2,
            8,
            false,
        ),
    )
    .unwrap();

    let mut args = vec!["run", "--seed", "7"];
    args.extend_from_slice(PROD);
    args.push(os4_prog.to_str().unwrap());
    let (ok, stdout, stderr) = run_nsl(&args, &tmp, &[]);
    assert!(ok, "OS4 Path B run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");

    assert!(
        stderr.contains("[nsl-matmul] parameter storage: os4"),
        "missing OS4 runtime banner:\n{stderr}"
    );
    let c = parse_os4_counts(&stderr);
    eprintln!("[os4_gate] Path B counts: {c:?}");
    assert!(c["fwd"] > 0, "expected fwd > 0: {c:?}");
    assert!(c["dgrad"] + c["dgrad-acc"] > 0, "expected dgrad > 0: {c:?}");
    assert!(c["wgrad"] > 0, "expected wgrad > 0: {c:?}");
    assert!(c["opt"] > 0, "expected opt > 0: {c:?}");
    assert!(c["exempt"] > 0, "expected exempt > 0: {c:?}");
    assert!(c["tied_emb"] > 0, "expected tied_emb > 0: {c:?}");
    assert_eq!(c["declined"], 0, "expected declined == 0: {c:?}");

    let losses = parse_losses(&stdout);
    assert_eq!(losses.len(), 8, "expected 8 micro-batch losses:\n{stdout}");
    assert!(losses.iter().all(|x| x.is_finite()), "non-finite loss: {losses:?}");
    assert!(
        *losses.last().unwrap() < losses[0],
        "expected decreasing loss: first={} last={}",
        losses[0],
        losses.last().unwrap()
    );

    let ckpt_diff = parse_named_scalar(&stdout, "CKPT_MAX_DIFF");
    eprintln!("[os4_gate] Path B ckpt roundtrip max_diff={ckpt_diff:.3e}");
    assert!(ckpt_diff < 1e-4, "checkpoint roundtrip logit mismatch: {ckpt_diff}");

    let os4_mp = parse_named_scalar(&stdout, "PEAK_M_PARTIAL");
    let os4_static = parse_named_scalar(&stdout, "PEAK_WEIGHTS")
        + parse_named_scalar(&stdout, "PEAK_OPTIM_M")
        + parse_named_scalar(&stdout, "PEAK_OPTIM_V")
        + os4_mp;
    assert_eq!(os4_mp, 0.0, "OS4 must allocate 0 bytes of f32 m_partial, got {os4_mp}");

    // Compare static weights + optimizer + m_partial VRAM against BF16-split baseline.
    let mut bargs = vec!["run", "--seed", "7"];
    bargs.extend_from_slice(PROD);
    bargs.push(bf16_prog.to_str().unwrap());
    let (bok, bstdout, bstderr) = run_nsl(&bargs, &tmp, &[]);
    assert!(bok, "BF16 baseline failed:\nstdout:\n{bstdout}\nstderr:\n{bstderr}");
    let bf16_static = parse_named_scalar(&bstdout, "PEAK_WEIGHTS")
        + parse_named_scalar(&bstdout, "PEAK_OPTIM_M")
        + parse_named_scalar(&bstdout, "PEAK_OPTIM_V")
        + parse_named_scalar(&bstdout, "PEAK_M_PARTIAL");
    eprintln!(
        "[os4_gate] static VRAM: OS4={:.2} MiB vs BF16-split={:.2} MiB ({:.2}x reduction)",
        os4_static / 1_048_576.0,
        bf16_static / 1_048_576.0,
        bf16_static / os4_static.max(1.0)
    );
    assert!(
        os4_static < bf16_static * 0.5,
        "expected >=2x static VRAM reduction vs BF16-split: os4={os4_static} bf16={bf16_static}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
#[ignore = "requires CUDA sm_120a GPU"]
fn os4_path_c_nvfp4_adamw_e2e() {
    let tmp = work_dir("path_c");
    let prog = tmp.join("os4_c.nsl");
    std::fs::write(
        &prog,
        mini_transformer_src(
            r#"precision="bf16", param_dtype="os4", gemm_dtype="nvfp4""#,
            "AdamW(lr=0.005, weight_decay=0.01, beta1=0.9, beta2=0.95, eps=1e-8)",
            2,
            6,
            false,
        ),
    )
    .unwrap();

    let mut args = vec!["run", "--seed", "7"];
    args.extend_from_slice(PROD);
    args.push(prog.to_str().unwrap());
    let (ok, stdout, stderr) = run_nsl(&args, &tmp, &[]);
    assert!(ok, "OS4 Path C run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(
        stderr.contains("[nsl-matmul] projection GEMMs: NVFP4"),
        "missing NVFP4 banner:\n{stderr}"
    );
    let c = parse_os4_counts(&stderr);
    eprintln!("[os4_gate] Path C counts: {c:?}");
    assert!(c["fwd"] > 0 && c["wgrad"] > 0 && c["opt"] > 0 && c["declined"] == 0, "{c:?}");
    let losses = parse_losses(&stdout);
    assert_eq!(losses.len(), 6);
    assert!(losses.iter().all(|x| x.is_finite()), "non-finite loss: {losses:?}");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
#[ignore = "requires CUDA sm_120a GPU"]
fn os4_muon_hybrid_e2e() {
    let tmp = work_dir("muon");
    let prog = tmp.join("os4_muon.nsl");
    std::fs::write(
        &prog,
        mini_transformer_src(
            r#"precision="bf16", param_dtype="os4", gemm_dtype="mxfp8""#,
            "Muon(lr=0.02, adamw_lr=0.003, momentum=0.95, weight_decay=0.01, beta1=0.9, beta2=0.95, eps=1e-8)",
            2,
            6,
            false,
        ),
    )
    .unwrap();

    let mut args = vec!["run", "--seed", "7"];
    args.extend_from_slice(PROD);
    args.push(prog.to_str().unwrap());
    let (ok, stdout, stderr) = run_nsl(&args, &tmp, &[]);
    assert!(ok, "OS4 MuonHybrid run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    let c = parse_os4_counts(&stderr);
    eprintln!("[os4_gate] MuonHybrid counts: {c:?}");
    assert!(c["fwd"] > 0 && c["wgrad"] > 0 && c["opt"] > 0 && c["declined"] == 0, "{c:?}");
    let losses = parse_losses(&stdout);
    assert_eq!(losses.len(), 6);
    assert!(losses.iter().all(|x| x.is_finite()), "non-finite loss: {losses:?}");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
#[ignore = "requires CUDA sm_120a GPU"]
fn os4_step_graph_capture_and_replay_e2e() {
    let tmp = work_dir("step_graph");
    let prog = tmp.join("os4_sg.nsl");
    std::fs::write(
        &prog,
        mini_transformer_src(
            r#"precision="bf16", param_dtype="os4", gemm_dtype="mxfp8""#,
            "AdamW(lr=0.005, weight_decay=0.01, beta1=0.9, beta2=0.95, eps=1e-8)",
            1,
            6,
            false,
        ),
    )
    .unwrap();

    let mut args = vec!["run", "--seed", "7"];
    args.extend_from_slice(PROD);
    args.push(prog.to_str().unwrap());
    let (ok, stdout, stderr) = run_nsl(&args, &tmp, &[("NSL_CUDA_GRAPH_LOG", "1")]);
    assert!(ok, "OS4 StepGraph run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(
        stderr.contains("[step-graph] captured full training step"),
        "expected StepGraph capture in stderr:\n{stderr}"
    );
    let c = parse_os4_counts(&stderr);
    eprintln!("[os4_gate] StepGraph counts: {c:?}");
    assert!(c["fwd"] > 0 && c["wgrad"] > 0 && c["opt"] > 0 && c["declined"] == 0, "{c:?}");
    let losses = parse_losses(&stdout);
    assert_eq!(losses.len(), 6);
    assert!(losses.iter().all(|x| x.is_finite()), "non-finite loss under StepGraph: {losses:?}");
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Regression for Defects #1 (Muon + StepGraph 100x LR blowup) & #4 (Muon momentum + ns_steps).
#[test]
#[ignore = "requires CUDA sm_120a GPU"]
fn os4_muon_step_graph_vs_eager_and_hparams_parity() {
    let tmp = work_dir("muon_sg_parity");
    let mk_src = |opt_line: &str| {
        format!(
            r#"from nsl.nn.norms import RMSNorm
from nsl.nn.gqa import GroupedQueryAttention
from nsl.nn.losses import cross_entropy

model Block:
    param attn_norm: RMSNorm = RMSNorm(256)
    param attn: GroupedQueryAttention = GroupedQueryAttention(256, 4, 2, 64, 0.0, 128, 10000.0, 2)
    param ffn_norm: RMSNorm = RMSNorm(256)
    param w_gate: Tensor = randn([256, 512]) * full([1], 0.05)
    param w_up: Tensor = randn([256, 512]) * full([1], 0.05)
    param w_down: Tensor = randn([512, 256]) * full([1], 0.03)

    fn forward(self, x: Tensor, training: bool) -> Tensor:
        let h = x + self.attn.forward(self.attn_norm.forward(x), training)
        let n = self.ffn_norm.forward(h)
        return h + (silu(n @ self.w_gate) * (n @ self.w_up)) @ self.w_down

model Probe:
    param embed: Tensor = randn([1024, 256]) * full([1], 0.02)
    param blocks: [Block; 2] = Block()
    param norm: RMSNorm = RMSNorm(256)

    fn forward_train(self, input_ids: Tensor, training: bool) -> Tensor:
        let sh = input_ids.shape
        let b = sh[0]
        let s = sh[1]
        let emb = embedding_lookup(self.embed, input_ids.reshape([b * s]))
        let x = emb.reshape([b, s, 256])
        for block in self.blocks:
            x = block.forward(x, training)
        x = self.norm.forward(x)
        return x @ self.embed.transpose(0, 1)

let m = Probe()
m.to(cuda)
let e0 = m.embed.clone()
let n0 = m.norm.weight.clone()
let wd0 = m.blocks[1].w_down.clone()
let wu0 = m.blocks[1].w_up.clone()

let unit = arange(128)
let tokens = unit.reshape([1, 128]).expand([16, 128]).contiguous().reshape([2048])
let loader = DataLoader(tokens, batch_size=2, seq_len=128, shuffle=false, drop_last=true)

print("LOSS_STREAM_BEGIN")
@fused_lm_ce(enabled=true, vocab_size=1024, hidden_size=256, batch_size=2, seq_len=128)
train(model=m, epochs=1, grad_accumulation=1, grad_clip=1.0, precision="bf16", param_dtype="os4", gemm_dtype="mxfp8"):
    optimizer: {opt_line}
    step(batch):
        let logits = m.forward_train(batch.input_ids, true)
        let loss = cross_entropy(logits.reshape([256, 1024]), batch.labels.reshape([256]))
    callbacks:
        on_step(step, loss):
            print(loss)
print("LOSS_STREAM_END")
let de = (m.embed - e0)
let dn = (m.norm.weight - n0)
let dwd = (m.blocks[1].w_down - wd0)
let dwu = (m.blocks[1].w_up - wu0)
print("D_EMBED")
print(sqrt((de * de).sum().item() / 262144.0))
print("D_NORM")
print(sqrt((dn * dn).sum().item() / 256.0))
print("D_WDOWN")
print(sqrt((dwd * dwd).sum().item() / 131072.0))
print("D_WUP")
print(sqrt((dwu * dwu).sum().item() / 131072.0))
"#
        )
    };

    let p_base = tmp.join("muon_base.nsl");
    std::fs::write(
        &p_base,
        mk_src("Muon(lr=0.002, adamw_lr=0.00002, momentum=0.95, ns_steps=5, weight_decay=0.0, beta1=0.9, beta2=0.95, eps=1e-8)"),
    )
    .unwrap();

    let mut args = vec!["run", "--seed", "7"];
    args.extend_from_slice(PROD);
    args.push(p_base.to_str().unwrap());

    let (ok_e, out_e, err_e) = run_nsl(&args, &tmp, &[("NSL_CUDA_GRAPHS", "0")]);
    assert!(ok_e, "Muon eager failed:\n{out_e}\n{err_e}");
    let (ok_g, out_g, err_g) = run_nsl(&args, &tmp, &[("NSL_CUDA_GRAPHS", "1"), ("NSL_CUDA_GRAPH_LOG", "1")]);
    assert!(ok_g, "Muon StepGraph failed:\n{out_g}\n{err_g}");
    assert!(
        err_g.contains("[step-graph] captured full training step"),
        "expected StepGraph capture:\n{err_g}"
    );

    for k in ["D_EMBED", "D_NORM", "D_WDOWN", "D_WUP"] {
        let ve = parse_named_scalar(&out_e, k);
        let vg = parse_named_scalar(&out_g, k);
        let ratio = vg / ve.max(1e-12);
        eprintln!("[muon_sg] {k}: eager={ve:.6} step_graph={vg:.6} ratio={ratio:.3}");
        assert!(
            (0.65..=1.50).contains(&ratio),
            "Muon StepGraph vs Eager LR mismatch on {k}: eager={ve} graph={vg} ratio={ratio}"
        );
    }

    // Defect #4: changing momentum & ns_steps must take real effect (not ignored/hardcoded).
    let p_alt = tmp.join("muon_alt.nsl");
    std::fs::write(
        &p_alt,
        mk_src("Muon(lr=0.002, adamw_lr=0.00002, momentum=0.0, ns_steps=1, weight_decay=0.0, beta1=0.9, beta2=0.95, eps=1e-8)"),
    )
    .unwrap();
    let mut alt_args = vec!["run", "--seed", "7"];
    alt_args.extend_from_slice(PROD);
    alt_args.push(p_alt.to_str().unwrap());
    let (ok_a, out_a, err_a) = run_nsl(&alt_args, &tmp, &[("NSL_CUDA_GRAPHS", "0")]);
    assert!(ok_a, "Muon alt hparams failed:\n{out_a}\n{err_a}");
    let wd_base = parse_named_scalar(&out_e, "D_WDOWN");
    let wd_alt = parse_named_scalar(&out_a, "D_WDOWN");
    eprintln!("[muon_hparams] D_WDOWN (mom=0.95,ns=5)={wd_base:.6} vs (mom=0.0,ns=1)={wd_alt:.6}");
    assert!(
        (wd_base - wd_alt).abs() > 1e-4,
        "Muon momentum/ns_steps had no effect: base={wd_base} alt={wd_alt}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Regression for Defects #2 (plain --source-ad), #6 (NSL_OS4_LIB_PATH no fallback), #7 (no_decay roles).
#[test]
#[ignore = "requires CUDA sm_120a GPU"]
fn os4_plain_source_ad_no_decay_and_missing_lib_path() {
    let tmp = work_dir("defects_2_6_7");

    // Defect #2: plain `nsl run --source-ad` (NO --fuse-rmsnorm-backward, NO --fuse-wgrad-accum!)
    let p_plain = tmp.join("plain_sad.nsl");
    std::fs::write(
        &p_plain,
        mini_transformer_src(
            r#"precision="bf16", param_dtype="os4", gemm_dtype="mxfp8""#,
            "AdamW(lr=0.005, weight_decay=0.01, beta1=0.9, beta2=0.95, eps=1e-8)",
            2,
            4,
            false,
        ),
    )
    .unwrap();
    let (ok_p, out_p, err_p) = run_nsl(
        &["run", "--seed", "7", "--source-ad", p_plain.to_str().unwrap()],
        &tmp,
        &[],
    );
    assert!(ok_p, "plain --source-ad OS4 run failed:\n{out_p}\n{err_p}");
    let cp = parse_os4_counts(&err_p);
    assert!(cp["fwd"] > 0 && cp["opt"] > 0 && cp["declined"] == 0, "{cp:?}");
    let lp = parse_losses(&out_p);
    assert_eq!(lp.len(), 4);
    assert!(lp.iter().all(|x| x.is_finite()), "non-finite loss: {lp:?}");

    // Defect #6: explicit NSL_OS4_LIB_PATH to nonexistent path MUST fail loudly (no fallback).
    let (ok_bad, _out_bad, err_bad) = run_nsl(
        &["run", "--seed", "7", "--source-ad", p_plain.to_str().unwrap()],
        &tmp,
        &[("NSL_OS4_LIB_PATH", "/nonexistent/does_not_exist_libnsl_os4.so")],
    );
    assert!(!ok_bad, "explicit missing NSL_OS4_LIB_PATH must fail loudly");
    assert!(
        err_bad.contains("/nonexistent/does_not_exist_libnsl_os4.so"),
        "expected missing NSL_OS4_LIB_PATH diagnostic, got:\n{err_bad}"
    );

    // Defect #7: `no_decay=["embedding", "vector"]` must truly exempt `embed` from weight decay.
    let mk_wd_src = |no_decay: &str| {
        format!(
            r#"from nsl.nn.norms import RMSNorm
from nsl.nn.gqa import GroupedQueryAttention
from nsl.nn.losses import cross_entropy

model Block:
    param attn_norm: RMSNorm = RMSNorm(256)
    param attn: GroupedQueryAttention = GroupedQueryAttention(256, 4, 2, 64, 0.0, 128, 10000.0, 2)
    param ffn_norm: RMSNorm = RMSNorm(256)
    param w_gate: Tensor = randn([256, 512]) * full([1], 0.05)
    param w_up: Tensor = randn([256, 512]) * full([1], 0.05)
    param w_down: Tensor = randn([512, 256]) * full([1], 0.03)

    fn forward(self, x: Tensor, training: bool) -> Tensor:
        let h = x + self.attn.forward(self.attn_norm.forward(x), training)
        let n = self.ffn_norm.forward(h)
        return h + (silu(n @ self.w_gate) * (n @ self.w_up)) @ self.w_down

model Probe:
    param embed: Tensor = randn([1024, 256]) * full([1], 0.05)
    param blocks: [Block; 2] = Block()
    param norm: RMSNorm = RMSNorm(256)

    fn forward_train(self, input_ids: Tensor, training: bool) -> Tensor:
        let sh = input_ids.shape
        let b = sh[0]
        let s = sh[1]
        let emb = embedding_lookup(self.embed, input_ids.reshape([b * s]))
        let x = emb.reshape([b, s, 256])
        for block in self.blocks:
            x = block.forward(x, training)
        x = self.norm.forward(x)
        return x @ self.embed.transpose(0, 1)

let m = Probe()
m.to(cuda)
print("INIT_EMBED_L2")
print(sqrt((m.embed * m.embed).sum().item()))

let unit = arange(128)
let tokens = unit.reshape([1, 128]).expand([8, 128]).contiguous().reshape([1024])
let loader = DataLoader(tokens, batch_size=2, seq_len=128, shuffle=false, drop_last=true)

@fused_lm_ce(enabled=true, vocab_size=1024, hidden_size=256, batch_size=2, seq_len=128)
train(model=m, epochs=1, grad_accumulation=1, grad_clip=1.0, precision="bf16", param_dtype="os4", gemm_dtype="mxfp8"):
    optimizer: AdamW(lr=0.01, weight_decay=50.0, beta1=0.9, beta2=0.95, eps=1e-8, no_decay={no_decay})
    step(batch):
        let logits = m.forward_train(batch.input_ids, true)
        let loss = cross_entropy(logits.reshape([256, 1024]), batch.labels.reshape([256]))

print("FINAL_EMBED_L2")
print(sqrt((m.embed * m.embed).sum().item()))
"#
        )
    };
    let p_dec = tmp.join("wd_decay.nsl");
    let p_nod = tmp.join("wd_nodecay.nsl");
    std::fs::write(&p_dec, mk_wd_src(r#"["vector"]"#)).unwrap();
    std::fs::write(&p_nod, mk_wd_src(r#"["embedding", "vector"]"#)).unwrap();

    let mut a_dec = vec!["run", "--seed", "7"];
    a_dec.extend_from_slice(PROD);
    a_dec.push(p_dec.to_str().unwrap());
    let (ok_d, out_d, err_d) = run_nsl(&a_dec, &tmp, &[("NSL_CUDA_GRAPHS", "0")]);
    assert!(ok_d, "wd_decay failed:\n{out_d}\n{err_d}");

    let mut a_nod = vec!["run", "--seed", "7"];
    a_nod.extend_from_slice(PROD);
    a_nod.push(p_nod.to_str().unwrap());
    let (ok_n, out_n, err_n) = run_nsl(&a_nod, &tmp, &[("NSL_CUDA_GRAPHS", "0")]);
    assert!(ok_n, "wd_nodecay failed:\n{out_n}\n{err_n}");

    let init_l2 = parse_named_scalar(&out_n, "INIT_EMBED_L2");
    let decay_l2 = parse_named_scalar(&out_d, "FINAL_EMBED_L2");
    let nodecay_l2 = parse_named_scalar(&out_n, "FINAL_EMBED_L2");
    eprintln!(
        "[no_decay] embed L2: init={init_l2:.4} decayed={decay_l2:.4} exempt={nodecay_l2:.4}"
    );
    assert!(
        decay_l2 < init_l2 * 0.4,
        "expected strong decay on embed without exemption: init={init_l2} decayed={decay_l2}"
    );
    assert!(
        nodecay_l2 > init_l2 * 0.85,
        "expected embed exempt from weight decay under no_decay=[\"embedding\",\"vector\"]: init={init_l2} exempt={nodecay_l2}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Regression for Defect #3: StepGraph padding-batch eager fallback (`nv != cap_num_valid`)
/// followed by subsequent `CUgraphExec` replay must neither UAF transient grad buffers
/// nor carry over stale gradients.
#[test]
#[ignore = "requires CUDA sm_120a GPU"]
fn os4_step_graph_padding_batch_fallback_no_uaf() {
    let tmp = work_dir("sg_pad_fallback");
    let prog = tmp.join("sg_pad.nsl");
    // 7 batches of 2*128=256 tokens (1792 tokens total). Batch 5 (offset 1280..1536)
    // contains pack_separator tokens (id=127) so its valid-label count differs from
    // capture batch 3 -> triggers `nv != cap_num_valid` eager fallback on step 5,
    // then resumes `CUgraphExec` replay on step 6!
    let src = r#"from nsl.nn.norms import RMSNorm
from nsl.nn.gqa import GroupedQueryAttention
from nsl.nn.losses import cross_entropy

model Block:
    param attn_norm: RMSNorm = RMSNorm(256)
    param attn: GroupedQueryAttention = GroupedQueryAttention(256, 4, 2, 64, 0.0, 128, 10000.0, 2)
    param ffn_norm: RMSNorm = RMSNorm(256)
    param w_gate: Tensor = randn([256, 512]) * full([1], 0.05)
    param w_up: Tensor = randn([256, 512]) * full([1], 0.05)
    param w_down: Tensor = randn([512, 256]) * full([1], 0.03)

    fn forward(self, x: Tensor, training: bool) -> Tensor:
        let h = x + self.attn.forward(self.attn_norm.forward(x), training)
        let n = self.ffn_norm.forward(h)
        return h + (silu(n @ self.w_gate) * (n @ self.w_up)) @ self.w_down

model Probe:
    param embed: Tensor = randn([2048, 256]) * full([1], 0.02)
    param blocks: [Block; 2] = Block()
    param norm: RMSNorm = RMSNorm(256)

    fn forward_train(self, input_ids: Tensor, training: bool) -> Tensor:
        let sh = input_ids.shape
        let b = sh[0]
        let s = sh[1]
        let emb = embedding_lookup(self.embed, input_ids.reshape([b * s]))
        let x = emb.reshape([b, s, 256])
        for block in self.blocks:
            x = block.forward(x, training)
        x = self.norm.forward(x)
        return x @ self.embed.transpose(0, 1)

let m = Probe()
m.to(cuda)

# 7 batches of 2*128=256 tokens = 1792 tokens. Token id 1285 appears ONLY in batch 5
# (1280..1536), so `packing=true, pack_separator=1285` masks a label in batch 5
# (nv=255 != cap_num_valid=256) -> triggers StepGraph eager fallback on step 5,
# then resumes CUgraphExec replay on step 6!
let tokens = arange(1792)
let loader = DataLoader(tokens, batch_size=2, seq_len=128, shuffle=false, drop_last=true, packing=true, pack_separator=1285)

print("LOSS_STREAM_BEGIN")
@fused_lm_ce(enabled=true, vocab_size=2048, hidden_size=256, batch_size=2, seq_len=128)
train(model=m, epochs=1, grad_accumulation=1, grad_clip=1.0, precision="bf16", param_dtype="os4", gemm_dtype="mxfp8"):
    optimizer: AdamW(lr=0.005, weight_decay=0.01, beta1=0.9, beta2=0.95, eps=1e-8)
    step(batch):
        let logits = m.forward_train(batch.input_ids, true)
        let loss = cross_entropy(logits.reshape([256, 2048]), batch.labels.reshape([256]))
    callbacks:
        on_step(step, loss):
            print(loss)
print("LOSS_STREAM_END")
"#;
    std::fs::write(&prog, src).unwrap();

    let mut args = vec!["run", "--seed", "7"];
    args.extend_from_slice(PROD);
    args.push(prog.to_str().unwrap());
    let (ok, stdout, stderr) = run_nsl(&args, &tmp, &[("NSL_CUDA_GRAPH_LOG", "1")]);
    assert!(ok, "StepGraph padding-batch fallback failed:\n{stdout}\n{stderr}");
    assert!(
        stderr.contains("[step-graph] captured full training step"),
        "expected StepGraph capture:\n{stderr}"
    );
    let losses = parse_losses(&stdout);
    assert_eq!(losses.len(), 7, "expected 7 step losses:\n{stdout}");
    assert!(losses.iter().all(|x| x.is_finite()), "non-finite loss: {losses:?}");
    let c = parse_os4_counts(&stderr);
    assert_eq!(c["declined"], 0, "{c:?}");
    let _ = std::fs::remove_dir_all(&tmp);
}
