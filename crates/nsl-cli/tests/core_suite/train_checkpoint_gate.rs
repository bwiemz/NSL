//! Milestone B gates for full-train-state checkpoint/restart.
//!
//! `train(checkpoint_save=…, checkpoint_every=N)` writes θ (`.nslm`) plus an
//! `.optim` sidecar (AdamW m/v + the micro-batch step counter) at optimizer-
//! step boundaries, atomically (tmp + rename). `checkpoint_load=…` restores
//! all of it and seeds the step counter, so bias correction, the scheduler,
//! and the checkpoint cadence continue instead of re-warming.
//!
//! The headline gate is BIT-EXACTNESS on CPU: an interrupted run (save at
//! step 6, new process, resume, 3 more steps) must print byte-identical loss
//! lines to an uninterrupted 9-step control. CPU f64 with a fixed input is
//! deterministic, so any drift — a moment not restored, a step counter
//! re-zeroed (bias correction re-warms: m̂ = m/(1-β₁ᵗ) is 10x at t=1), an
//! LR-schedule reset — turns the gate red. A loss-level "close enough"
//! check would pass all of those (the srbf16_campaign RESUMED check
//! tolerates half the parent's loss drop; this gate exists to be strict
//! where strictness is cheap).
//!
//! GPU-scale resume continuity for the 1B workload is validated by the
//! endurance harness (models/benchmarks/endurance_1b.py), not here — at 1B
//! bit-identity is not an environment guarantee (TF32 GEMMs, fused-CE
//! backward atomics; see long_run_drift_gpu_gate's control-vs-control
//! doctrine). The GPU restore path itself (moments copied into device
//! tensors, the 1B postures) is gated at toy scale by
//! train_checkpoint_resume_gpu.rs.

use std::process::Command;

fn repo_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

/// A tiny AdamW training program. `train_cfg` is spliced into the train(...)
/// arg list verbatim; the loss stream prints one (step, loss) line pair per
/// micro-batch.
fn fixture(train_cfg: &str, optimizer: &str) -> String {
    format!(
        r#"from nsl.nn.losses import mse_loss

model Tiny:
    w: Tensor = ones([2, 2])

    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

let m = Tiny()

let x = full([2, 2], 2.0)
let y = zeros([2, 2])
train(model = m{train_cfg}):
    optimizer: {optimizer}
    step(batch):
        let pred = m.forward(x)
        let loss = mse_loss(pred, y)
    callbacks:
        on_step(step, loss):
            print(step)
            print(loss)

print("FIXTURE_DONE")
"#
    )
}

struct RunOut {
    ok: bool,
    stdout: String,
    stderr: String,
}

fn run_in(dir: &std::path::Path, name: &str, src: &str) -> RunOut {
    let root = repo_root();
    let prog = dir.join(name);
    std::fs::write(&prog, src).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["run", "--source-ad"])
        .arg(&prog)
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl run");
    RunOut {
        ok: out.status.success(),
        stdout: String::from_utf8_lossy(&out.stdout).to_string(),
        stderr: String::from_utf8_lossy(&out.stderr).to_string(),
    }
}

fn fresh_dir(tag: &str) -> std::path::PathBuf {
    let tmp = std::env::temp_dir().join(format!("nsl_ckptgate_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    tmp
}

/// The loss stream: (step, loss) line pairs from stdout, as raw strings —
/// raw because the comparison below is BYTE equality, not parsed-float
/// closeness.
fn loss_lines(stdout: &str) -> Vec<(String, String)> {
    let lines: Vec<&str> = stdout.lines().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < lines.len() {
        if lines[i].trim().parse::<i64>().is_ok() {
            out.push((lines[i].trim().to_string(), lines[i + 1].trim().to_string()));
            i += 2;
        } else {
            i += 1;
        }
    }
    out
}

#[test]
fn resume_is_bit_exact_with_uninterrupted_control() {
    let tmp = fresh_dir("bitexact");

    // Phase A: 6 micro-batches, save every 2 optimizer steps (accum=1).
    let a = run_in(
        &tmp,
        "phase_a.nsl",
        &fixture(
            r#", epochs = 6, checkpoint_save = "ck.nslm", checkpoint_every = 2"#,
            "AdamW(lr = 0.01)",
        ),
    );
    assert!(a.ok, "phase A failed:\n{}", a.stderr);
    let saves = a.stderr.matches("[checkpoint] saved:").count();
    assert_eq!(saves, 3, "expected saves at steps 2/4/6:\n{}", a.stderr);
    assert!(
        a.stderr.contains("at micro-batch step 6"),
        "last save must be the step-6 boundary:\n{}",
        a.stderr
    );
    assert!(tmp.join("ck.nslm").exists(), "θ checkpoint missing");
    assert!(tmp.join("ck.nslm.optim").exists(), "optim sidecar missing");

    // Phase B: NEW process, resume, run out to the TOTAL of 9.
    //
    // Item 8 fixed the meaning of `epochs` under resume: it is the run total,
    // not "how many more". Before, a resumed run restarted the epoch counter
    // at 0, so an unedited re-run of a recipe trained its full epoch budget a
    // SECOND time, and an author who wanted the real remainder had to compute
    // it by hand from a step counter. Now the checkpoint carries the epoch
    // and the loop continues into it — which is also what makes the loader
    // position meaningful (epoch 3 slot 412 is a position, 0 is not).
    let b = run_in(
        &tmp,
        "phase_b.nsl",
        &fixture(r#", epochs = 9, checkpoint_load = "ck.nslm""#, "AdamW(lr = 0.01)"),
    );
    assert!(b.ok, "phase B failed:\n{}", b.stderr);
    assert!(
        b.stderr.contains("[checkpoint] resumed:") && b.stderr.contains("step 6"),
        "resume witness missing:\n{}",
        b.stderr
    );

    // Control: 9 steps uninterrupted, in its own dir so it cannot touch the
    // checkpoint files.
    let ctl_dir = fresh_dir("bitexact_ctl");
    let c = run_in(
        &ctl_dir,
        "control.nsl",
        &fixture(", epochs = 9", "AdamW(lr = 0.01)"),
    );
    assert!(c.ok, "control failed:\n{}", c.stderr);

    let b_stream = loss_lines(&b.stdout);
    let c_stream = loss_lines(&c.stdout);
    assert_eq!(b_stream.len(), 3, "resumed run must print steps 7..9:\n{}", b.stdout);
    assert_eq!(c_stream.len(), 9, "control must print steps 1..9:\n{}", c.stdout);
    // Steps continue from the restored counter — 7, 8, 9 — and every loss
    // byte matches the uninterrupted control. This is the whole contract:
    // a resumed run is indistinguishable from one that never stopped.
    assert_eq!(
        b_stream,
        c_stream[6..].to_vec(),
        "resumed trajectory diverged from the uninterrupted control"
    );

    let _ = std::fs::remove_dir_all(&tmp);
    let _ = std::fs::remove_dir_all(&ctl_dir);
}

#[test]
fn checkpoint_cadence_respects_grad_accumulation() {
    let tmp = fresh_dir("accum");
    // accum=2: 6 micro-batches = 3 optimizer steps; every=1 must save at
    // micro-batch steps 2, 4, 6 — never mid-accumulation.
    let a = run_in(
        &tmp,
        "accum.nsl",
        &fixture(
            r#", epochs = 6, grad_accumulation = 2, checkpoint_save = "ck.nslm", checkpoint_every = 1"#,
            "AdamW(lr = 0.01)",
        ),
    );
    assert!(a.ok, "accum run failed:\n{}", a.stderr);
    for step in ["step 2", "step 4", "step 6"] {
        assert!(
            a.stderr.contains(&format!("at micro-batch {step}")),
            "missing boundary save at {step}:\n{}",
            a.stderr
        );
    }
    assert_eq!(
        a.stderr.matches("[checkpoint] saved:").count(),
        3,
        "a mid-accumulation save would corrupt the resume contract:\n{}",
        a.stderr
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn checkpoint_save_without_every_is_a_compile_error() {
    let tmp = fresh_dir("noevery");
    let r = run_in(
        &tmp,
        "noevery.nsl",
        &fixture(r#", epochs = 2, checkpoint_save = "ck.nslm""#, "AdamW(lr = 0.01)"),
    );
    assert!(!r.ok, "checkpoint_save without checkpoint_every must refuse");
    assert!(
        r.stderr.contains("checkpoint_every"),
        "refusal must name the missing arg:\n{}",
        r.stderr
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn checkpoint_refuses_non_adamw_optimizers() {
    let tmp = fresh_dir("sgd");
    let r = run_in(
        &tmp,
        "sgd.nsl",
        &fixture(
            r#", epochs = 2, checkpoint_save = "ck.nslm", checkpoint_every = 1"#,
            "SGD(lr = 0.01)",
        ),
    );
    assert!(!r.ok, "checkpoint under SGD must refuse (sidecar is AdamW m/v)");
    assert!(
        r.stderr.contains("AdamW"),
        "refusal must explain the optimizer contract:\n{}",
        r.stderr
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn missing_checkpoint_aborts_loudly() {
    let tmp = fresh_dir("missing");
    let r = run_in(
        &tmp,
        "missing.nsl",
        &fixture(r#", epochs = 2, checkpoint_load = "no_such.nslm""#, "AdamW(lr = 0.01)"),
    );
    assert!(
        !r.ok,
        "a resume from a missing checkpoint must abort, not silently start fresh"
    );
    assert!(
        r.stderr.contains("cannot read"),
        "abort must name the missing file:\n{}",
        r.stderr
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn non_literal_checkpoint_args_are_compile_errors() {
    let tmp = fresh_dir("nonlit");
    // A variable path defeats the literal-only contract the runtime length
    // read depends on (same contract as model_save).
    let src = fixture(", epochs = 2, checkpoint_save = p, checkpoint_every = 1", "AdamW(lr = 0.01)")
        .replace("let m = Tiny()", "let p = \"ck.nslm\"\nlet m = Tiny()");
    let r = run_in(&tmp, "nonlit.nsl", &src);
    assert!(!r.ok, "non-literal checkpoint_save must refuse");
    assert!(
        r.stderr.contains("string literal"),
        "refusal must state the literal contract:\n{}",
        r.stderr
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

/// External review 2026-10-06: the save renamed the model and then the
/// sidecar, so a crash between the two left the NEW model beside the OLD
/// sidecar -- refused at the next load, with the previous model already
/// overwritten. Both temporaries are now fsynced before the renames and the
/// renames are ordered, so that state always comes with the new sidecar
/// complete as `<path>.optim.tmp`, and the load completes the commit.
///
/// The state is built exactly: a step-2 sidecar (the "old" one) next to the
/// step-4 model, with the step-4 sidecar as the temporary. The resume must
/// finish the commit, continue from step 4, and match an uninterrupted run
/// byte for byte. Without the temporary it must refuse.
#[test]
fn a_save_interrupted_between_its_renames_resumes_from_the_new_generation() {
    let old = fresh_dir("interrupted_old");
    let a = run_in(
        &old,
        "a.nsl",
        &fixture(r#", epochs = 2, checkpoint_save = "ck.nslm", checkpoint_every = 2"#, "AdamW(lr = 0.01)"),
    );
    assert!(a.ok, "step-2 save failed:\n{}", a.stderr);

    let tmp = fresh_dir("interrupted");
    let b = run_in(
        &tmp,
        "b.nsl",
        &fixture(r#", epochs = 4, checkpoint_save = "ck.nslm", checkpoint_every = 2"#, "AdamW(lr = 0.01)"),
    );
    assert!(b.ok, "step-4 save failed:\n{}", b.stderr);
    assert!(!tmp.join("ck.nslm.tmp").exists() && !tmp.join("ck.nslm.optim.tmp").exists(), "a completed save leaves no temporaries");

    // The crash: the model was renamed, the sidecar was not.
    std::fs::rename(tmp.join("ck.nslm.optim"), tmp.join("ck.nslm.optim.tmp")).unwrap();
    std::fs::copy(old.join("ck.nslm.optim"), tmp.join("ck.nslm.optim")).unwrap();

    // Without the temporary there is nothing to finish: refused.
    let bare = fresh_dir("interrupted_bare");
    for f in ["ck.nslm", "ck.nslm.optim"] {
        std::fs::copy(tmp.join(f), bare.join(f)).unwrap();
    }
    let r = run_in(&bare, "r.nsl", &fixture(r#", epochs = 6, checkpoint_load = "ck.nslm""#, "AdamW(lr = 0.01)"));
    assert!(!r.ok && r.stderr.contains("was not saved with"), "a mismatched pair must be refused:\n{}", r.stderr);

    let r = run_in(&tmp, "r.nsl", &fixture(r#", epochs = 6, checkpoint_load = "ck.nslm""#, "AdamW(lr = 0.01)"));
    assert!(r.ok, "the resume must complete the commit:\n{}", r.stderr);
    assert!(r.stderr.contains("completing an interrupted save"), "{}", r.stderr);
    assert!(r.stderr.contains("[checkpoint] resumed:") && r.stderr.contains("step 4"), "{}", r.stderr);
    assert!(!tmp.join("ck.nslm.optim.tmp").exists(), "the temporary was renamed into place");

    let ctl = fresh_dir("interrupted_ctl");
    let c = run_in(&ctl, "c.nsl", &fixture(", epochs = 6", "AdamW(lr = 0.01)"));
    assert!(c.ok, "control failed:\n{}", c.stderr);
    let (resumed, control) = (loss_lines(&r.stdout), loss_lines(&c.stdout));
    assert!(!resumed.is_empty(), "the resumed run printed no losses:\n{}", r.stdout);
    for (step, loss) in &resumed {
        let want = control.iter().find(|(s, _)| s == step).map(|(_, l)| l);
        assert_eq!(Some(loss), want, "step {step}: the resumed run must continue the step-4 generation exactly");
    }
    for d in [old, tmp, bare, ctl] {
        let _ = std::fs::remove_dir_all(d);
    }
}

/// The pairing signature sampled the model's first and last MiB, so a
/// same-size change in between was invisible and the resume went ahead with
/// moments from another model (external review 2026-10-06). The sidecar now
/// records a SHA-256 of the whole file. The model here is > 2 MiB and the
/// flipped byte sits in its middle, outside both sampled windows.
#[test]
fn a_same_size_change_in_the_middle_of_the_model_is_refused() {
    let src = |cfg: &str| {
        format!(
            r#"from nsl.nn.losses import mse_loss

model Wide:
    w: Tensor = ones([2, 400000]) * 0.001

    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

let m = Wide()
let x = full([2, 2], 0.5)
let y = zeros([2, 400000])
train(model = m{cfg}):
    optimizer: AdamW(lr = 0.01)
    step(batch):
        let loss = mse_loss(m.forward(x), y)

print("FIXTURE_DONE")
"#
        )
    };
    let tmp = fresh_dir("midchange");
    let a = run_in(&tmp, "a.nsl", &src(r#", epochs = 1, checkpoint_save = "ck.nslm", checkpoint_every = 1"#));
    assert!(a.ok, "save failed:\n{}", a.stderr);
    let model = tmp.join("ck.nslm");
    let mut bytes = std::fs::read(&model).unwrap();
    assert!(bytes.len() > 3 << 20, "the model must exceed the two sampled MiB: {} bytes", bytes.len());
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x40;
    std::fs::write(&model, &bytes).unwrap();

    let r = run_in(&tmp, "r.nsl", &src(r#", epochs = 2, checkpoint_load = "ck.nslm""#));
    assert!(!r.ok, "a changed model must not resume:\n{}", r.stderr);
    assert!(r.stderr.contains("model sha256"), "refused by the whole-file hash:\n{}", r.stderr);
    let _ = std::fs::remove_dir_all(tmp);
}

/// Two same-shaped fields, declared in `order`. Swapping the declaration
/// order swaps the parameters' positions in every list the checkpoint walks.
fn two_field_fixture(order: [&str; 2], tail: &str) -> String {
    let field = |n: &str| match n {
        "a" => "    a: Tensor = ones([2, 2])\n",
        _ => "    b: Tensor = full([2, 2], 0.5)\n",
    };
    format!(
        r#"from nsl.nn.losses import mse_loss

model Two:
{}{}
    fn forward(self, x: Tensor) -> Tensor:
        return (x @ self.a) @ self.b

let m = Two()
let x = full([2, 2], 2.0)
let y = zeros([2, 2])
{tail}
print("FIXTURE_DONE")
"#,
        field(order[0]),
        field(order[1]),
    )
}

/// Same shapes, same dtypes, same count: before the load checked names, a
/// reordered model passed every check and resumed with `a`'s weights and
/// moments in `b` (external review 2026-10-06). Both the train resume and a
/// plain `model_load` must refuse it before copying anything.
#[test]
fn a_model_whose_parameters_were_reordered_is_refused() {
    let tmp = fresh_dir("reorder");
    let train = |cfg: &str| {
        format!(
            "train(model = m{cfg}):\n    optimizer: AdamW(lr = 0.01)\n    step(batch):\n        let loss = mse_loss(m.forward(x), y)\nmodel_save(m, \"w.nslm\")\n"
        )
    };
    let a = run_in(
        &tmp,
        "a.nsl",
        &two_field_fixture(["a", "b"], &train(r#", epochs = 2, checkpoint_save = "ck.nslm", checkpoint_every = 2"#)),
    );
    assert!(a.ok, "save failed:\n{}", a.stderr);

    // Unchanged order: both loads work.
    let same = run_in(
        &tmp,
        "same.nsl",
        &two_field_fixture(["a", "b"], "model_load(m, \"w.nslm\")\nmodel_load(m, \"ck.nslm\")\n"),
    );
    assert!(same.ok && same.stdout.contains("FIXTURE_DONE"), "an unchanged model must load both files:\n{}", same.stderr);

    let r = run_in(
        &tmp,
        "r.nsl",
        &two_field_fixture(["b", "a"], &train(r#", epochs = 4, checkpoint_load = "ck.nslm""#)),
    );
    assert!(!r.ok, "a reordered model must not resume:\n{}", r.stderr);
    assert!(r.stderr.contains("in the file but") && r.stderr.contains("in the model"), "{}", r.stderr);
    assert!(!r.stderr.contains("[checkpoint] resumed:"), "{}", r.stderr);

    let l = run_in(&tmp, "l.nsl", &two_field_fixture(["b", "a"], "model_load(m, \"w.nslm\")\n"));
    assert!(!l.ok && !l.stdout.contains("FIXTURE_DONE"), "a reordered model_load must refuse:\n{}", l.stderr);
    assert!(l.stderr.contains("tensor #0 is 'a' in the file but 'b' in the model"), "{}", l.stderr);
    let _ = std::fs::remove_dir_all(tmp);
}

/// A sidecar cut short used to be found while the moments were being
/// copied, after θ had already been overwritten. The whole layout is now
/// checked first, and the refusal says what is wrong with the file.
#[test]
fn a_truncated_sidecar_is_refused_before_anything_is_restored() {
    let tmp = fresh_dir("trunc_optim");
    let a = run_in(
        &tmp,
        "a.nsl",
        &fixture(r#", epochs = 2, checkpoint_save = "ck.nslm", checkpoint_every = 2"#, "AdamW(lr = 0.01)"),
    );
    assert!(a.ok, "save failed:\n{}", a.stderr);
    let optim = tmp.join("ck.nslm.optim");
    let bytes = std::fs::read(&optim).unwrap();
    std::fs::write(&optim, &bytes[..bytes.len() - 4]).unwrap();
    let r = run_in(&tmp, "r.nsl", &fixture(r#", epochs = 4, checkpoint_load = "ck.nslm""#, "AdamW(lr = 0.01)"));
    assert!(!r.ok, "a truncated sidecar must not resume:\n{}", r.stderr);
    assert!(r.stderr.contains("truncated or padded sidecar"), "{}", r.stderr);
    let _ = std::fs::remove_dir_all(tmp);
}

#[test]
fn checkpoint_save_and_model_save_create_missing_parent_dirs_end_to_end() {
    let tmp = fresh_dir("mkdir_parents");
    let src = r#"from nsl.nn.losses import mse_loss

model Tiny:
    w: Tensor = ones([2, 2])

    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

let m = Tiny()
let x = full([2, 2], 2.0)
let y = zeros([2, 2])
train(model = m, epochs = 2, checkpoint_save = "nested/train_ckpts/state.nslm", checkpoint_every = 2):
    optimizer: AdamW(lr = 0.01)
    step(batch):
        let pred = m.forward(x)
        let loss = mse_loss(pred, y)
    callbacks:
        on_step(step, loss):
            print(step)

model_save(m, "nested/final_ckpts/final.nslm")
print("MKDIR_SAVE_OK")
"#;
    let r = run_in(&tmp, "mkdir_save.nsl", src);
    assert!(r.ok, "saving into missing parent dirs failed:\nstdout:\n{}\nstderr:\n{}", r.stdout, r.stderr);
    assert!(r.stdout.contains("MKDIR_SAVE_OK"));
    assert!(tmp.join("nested/train_ckpts/state.nslm").is_file());
    assert!(tmp.join("nested/train_ckpts/state.nslm.optim").is_file());
    assert!(tmp.join("nested/final_ckpts/final.nslm").is_file());
    let _ = std::fs::remove_dir_all(tmp);
}

#[test]
fn model_scripts_select_final_before_bf16_before_state_and_support_cli_override() {
    let root = repo_root();
    let scripts = [
        "models/coder50m/generate.nsl",
        "models/coder500m/generate.nsl",
        "models/coder1b/generate.nsl",
        "models/coder7b/generate.nsl",
        "models/coder50m/finetune_lora.nsl",
        "models/coder500m/finetune_lora.nsl",
        "models/coder1b/finetune_lora.nsl",
        "models/coder7b/finetune_lora.nsl",
        "models/coder50m/quantize_export.nsl",
        "models/coder1b/quantize_export.nsl",
    ];
    let order = [
        "checkpoints/pretrain_prod_final.nslm",
        "checkpoints/pretrain_bf16_final.nslm",
        "checkpoints/pretrain_prod_state.nslm",
        "checkpoints/pretrain_bf16_state.nslm",
    ];

    for rel in scripts {
        let path = root.join(rel);
        let src = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("cannot read {rel}: {e}"));
        assert!(src.contains("args()"), "{rel}: must read CLI override via args()");
        assert!(src.contains("exit(1)"), "{rel}: must fail non-zero on missing explicit CLI checkpoint");

        // Locate the active fallback chain (after `let cli_args = args()`).
        let body = src
            .split("let cli_args = args()")
            .nth(1)
            .unwrap_or_else(|| panic!("{rel}: missing `let cli_args = args()` block"));
        let mut prev = 0usize;
        for cand in order {
            let needle = format!("file_exists(\"{cand}\")");
            let pos = body
                .find(&needle)
                .unwrap_or_else(|| panic!("{rel}: missing `{needle}` in checkpoint fallback chain"));
            assert!(
                pos >= prev,
                "{rel}: checkpoint candidate `{cand}` is out of priority order"
            );
            prev = pos;
        }

        let chk = Command::new(env!("CARGO_BIN_EXE_nsl"))
            .args(["check"])
            .arg(&path)
            .current_dir(path.parent().unwrap())
            .env("NSL_STDLIB_PATH", root.join("stdlib"))
            .output()
            .expect("spawn nsl check");
        assert!(
            chk.status.success(),
            "{rel}: `nsl check` failed:\n{}",
            String::from_utf8_lossy(&chk.stderr)
        );
    }

    // Also verify coder-rl/train_grpo.nsl SFT fallback and checkpoints/.gitkeep presence.
    let grpo_path = root.join("models/coder-rl/train_grpo.nsl");
    let grpo_src = std::fs::read_to_string(&grpo_path).unwrap();
    for needle in [
        "file_exists(\"checkpoints/policy_in.nslm\")",
        "file_exists(\"checkpoints/ref_policy.nslm\")",
        "file_exists(\"checkpoints/sft_final.nslm\")",
        "file_exists(\"checkpoints/sft_state.nslm\")",
    ] {
        assert!(grpo_src.contains(needle), "train_grpo.nsl missing `{needle}`");
    }
    let chk_grpo = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["check"])
        .arg(&grpo_path)
        .current_dir(grpo_path.parent().unwrap())
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl check train_grpo.nsl");
    assert!(
        chk_grpo.status.success(),
        "train_grpo.nsl `nsl check` failed:\n{}",
        String::from_utf8_lossy(&chk_grpo.stderr)
    );
    assert!(root.join("models/coder7b/checkpoints/.gitkeep").is_file());
    assert!(root.join("models/coder-rl/checkpoints/.gitkeep").is_file());
}

#[test]
fn checkpoint_selection_priority_and_cli_override_live_runtime() {
    let root = repo_root();
    let tmp = fresh_dir("ckpt_priority_live");

    // 1. Create 5 distinct checkpoints in a fresh checkpoints/ dir (exercising mkdir too).
    let writer_src = r#"model Tagged(v: float):
    param w: Tensor = full([2], v)
    fn forward(self, x: Tensor) -> Tensor:
        return x + self.w

let m1 = Tagged(11.0)
model_save(m1, "checkpoints/pretrain_prod_final.nslm")
let m2 = Tagged(22.0)
model_save(m2, "checkpoints/pretrain_bf16_final.nslm")
let m3 = Tagged(33.0)
model_save(m3, "checkpoints/pretrain_prod_state.nslm")
let m4 = Tagged(44.0)
model_save(m4, "checkpoints/pretrain_bf16_state.nslm")
let m5 = Tagged(55.0)
model_save(m5, "checkpoints/custom.nslm")
print("WROTE_5")
"#;
    let w = run_in(&tmp, "write_ckpts.nsl", writer_src);
    assert!(w.ok, "writer failed:\nstdout:\n{}\nstderr:\n{}", w.stdout, w.stderr);
    assert!(w.stdout.contains("WROTE_5"));

    // 2. Compile once and run the exact selector pattern used by generate/finetune_lora/quantize_export.
    let loader_src = r#"model Tagged(v: float):
    param w: Tensor = full([2], v)
    fn forward(self, x: Tensor) -> Tensor:
        return x + self.w

let m = Tagged(1.0)
let cli_args = args()
let ckpt_path = ""
if len(cli_args) > 1:
    ckpt_path = cli_args[1]
    if not file_exists(ckpt_path):
        print("ERROR: checkpoint not found: " + ckpt_path)
        exit(1)
elif file_exists("checkpoints/pretrain_prod_final.nslm"):
    ckpt_path = "checkpoints/pretrain_prod_final.nslm"
elif file_exists("checkpoints/pretrain_bf16_final.nslm"):
    ckpt_path = "checkpoints/pretrain_bf16_final.nslm"
elif file_exists("checkpoints/pretrain_prod_state.nslm"):
    ckpt_path = "checkpoints/pretrain_prod_state.nslm"
elif file_exists("checkpoints/pretrain_bf16_state.nslm"):
    ckpt_path = "checkpoints/pretrain_bf16_state.nslm"

if ckpt_path != "":
    model_load(m, ckpt_path)
    print("SELECTED=" + ckpt_path)
else:
    print("SELECTED=NONE")
print(m.w.mean().item())
"#;
    let loader_path = tmp.join("select_ckpt.nsl");
    std::fs::write(&loader_path, loader_src).unwrap();
    let bin_path = tmp.join("select_ckpt_bin");
    let build = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["build", "-o"])
        .arg(&bin_path)
        .arg(&loader_path)
        .current_dir(&tmp)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("build selector binary");
    assert!(
        build.status.success(),
        "failed to build selector binary:\n{}",
        String::from_utf8_lossy(&build.stderr)
    );

    let run_bin = |extra: &[&str]| -> (bool, String) {
        let out = Command::new(&bin_path)
            .args(extra)
            .current_dir(&tmp)
            .output()
            .expect("run selector binary");
        (
            out.status.success(),
            format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            ),
        )
    };

    // Case 1: explicit CLI override wins over all defaults.
    let (ok, out) = run_bin(&["checkpoints/custom.nslm"]);
    assert!(ok, "explicit CLI override failed:\n{out}");
    assert!(out.contains("SELECTED=checkpoints/custom.nslm") && out.contains("55"), "{out}");

    // Case 2: missing explicit CLI override exits non-zero.
    let (ok, out) = run_bin(&["checkpoints/does_not_exist.nslm"]);
    assert!(!ok, "missing CLI checkpoint must fail non-zero:\n{out}");
    assert!(out.contains("ERROR: checkpoint not found: checkpoints/does_not_exist.nslm"), "{out}");

    // Case 3: pretrain_prod_final wins first.
    let (ok, out) = run_bin(&[]);
    assert!(ok && out.contains("SELECTED=checkpoints/pretrain_prod_final.nslm") && out.contains("11"), "{out}");

    // Case 4: without pretrain_prod_final, pretrain_bf16_final beats pretrain_prod_state.
    std::fs::remove_file(tmp.join("checkpoints/pretrain_prod_final.nslm")).unwrap();
    let (ok, out) = run_bin(&[]);
    assert!(ok && out.contains("SELECTED=checkpoints/pretrain_bf16_final.nslm") && out.contains("22"), "{out}");

    // Case 5: without *_final, pretrain_prod_state beats pretrain_bf16_state.
    std::fs::remove_file(tmp.join("checkpoints/pretrain_bf16_final.nslm")).unwrap();
    let (ok, out) = run_bin(&[]);
    assert!(ok && out.contains("SELECTED=checkpoints/pretrain_prod_state.nslm") && out.contains("33"), "{out}");

    // Case 6: only pretrain_bf16_state left.
    std::fs::remove_file(tmp.join("checkpoints/pretrain_prod_state.nslm")).unwrap();
    let (ok, out) = run_bin(&[]);
    assert!(ok && out.contains("SELECTED=checkpoints/pretrain_bf16_state.nslm") && out.contains("44"), "{out}");

    // Case 7: none left -> falls back cleanly with smoke/random warning.
    std::fs::remove_file(tmp.join("checkpoints/pretrain_bf16_state.nslm")).unwrap();
    let (ok, out) = run_bin(&[]);
    assert!(ok && out.contains("SELECTED=NONE") && out.contains("1"), "{out}");

    let _ = std::fs::remove_dir_all(tmp);
}
