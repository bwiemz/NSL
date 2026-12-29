//! Production pretraining recipe agreement gate across ALL FOUR coder model
//! sizes (`coder50m`, `coder500m`, `coder1b`, `coder7b`) and BOTH shipped
//! recipes per size (`pretrain_bf16.nsl` portable BF16 + `pretrain_prod.nsl`
//! Blackwell MXFP8 flagship).
//!
//! Machine-checks:
//!   1. Zero hardcoded machine paths (`/home/`, `/Users/`, `C:/`, `/mnt/`).
//!   2. Exact agreement between `config.nsl` and both `pretrain_bf16.nsl` &
//!      `pretrain_prod.nsl` (batch, seq_len, grad_accumulation, tokens/step,
//!      lr, min_lr, warmup_steps, total_steps, decay_steps, weight_decay,
//!      beta1, beta2, grad_clip, pack_separator = EOS_TOKEN_ID = 32752).
//!   3. Unified v3 recipe discipline: `packing=true`, `forward_train_packed`,
//!      `schedule_unit="optimizer_step"`, `no_decay=["vector"]`,
//!      `first_moment_dtype="bf16"`, `warmup_stable_decay` with
//!      `warmup_steps + decay_steps <= total_steps`, `@fused_lm_ce`,
//!      `@no_grad` dual validation (`stack_val.bin` -> `VAL_LOSS_STACK`,
//!      `web_val.bin` -> `VAL_LOSS_WEB`), and `PEAK_*` counters on `pretrain_prod`.
//!   4. Documented `RUN` flags match `run_line_flags` in both directions, every
//!      recipe compiles cleanly under `--source-ad` + `run_line_flags`, and
//!      refuses tape AD because `precision="bf16"` requires `--source-ad`.
//!   5. `two_phase_clip` planned by `nsl check --training-report`, and
//!      `--layerwise-accum` still refuses `grad_clip`.
//!   6. `models/coder1b/pretrain_1b2048.nsl` endurance template stays separate
//!      and type-checks after placeholder substitution.

use std::path::PathBuf;

const IGNORE_PIN: &str = "--ignore-toolchain-pin";

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

struct RecipeSpec {
    dir: &'static str,
    file: &'static str,
    param_dtype: &'static str,
    gemm_dtype: Option<&'static str>,
    expects_peak_prints: bool,
    run_line_flags: &'static [&'static str],
}

const DEFAULT_FLAGS: &[&str] = &[
    "--checkpoint-blocks",
    "--checkpoint-selective",
    "--fuse-rmsnorm-backward",
    "--fuse-wgrad-accum",
];

const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        dir: "coder50m",
        file: "pretrain_bf16.nsl",
        param_dtype: "bf16-split",
        gemm_dtype: None,
        expects_peak_prints: false,
        run_line_flags: DEFAULT_FLAGS,
    },
    RecipeSpec {
        dir: "coder50m",
        file: "pretrain_prod.nsl",
        param_dtype: "bf16-split",
        gemm_dtype: Some("mxfp8"),
        expects_peak_prints: true,
        run_line_flags: DEFAULT_FLAGS,
    },
    RecipeSpec {
        dir: "coder500m",
        file: "pretrain_bf16.nsl",
        param_dtype: "bf16-split",
        gemm_dtype: None,
        expects_peak_prints: false,
        run_line_flags: DEFAULT_FLAGS,
    },
    RecipeSpec {
        dir: "coder500m",
        file: "pretrain_prod.nsl",
        param_dtype: "bf16-split",
        gemm_dtype: Some("mxfp8"),
        expects_peak_prints: true,
        run_line_flags: DEFAULT_FLAGS,
    },
    RecipeSpec {
        dir: "coder1b",
        file: "pretrain_bf16.nsl",
        param_dtype: "bf16-split",
        gemm_dtype: None,
        expects_peak_prints: false,
        run_line_flags: DEFAULT_FLAGS,
    },
    RecipeSpec {
        dir: "coder1b",
        file: "pretrain_prod.nsl",
        param_dtype: "bf16-split",
        gemm_dtype: Some("mxfp8"),
        expects_peak_prints: true,
        run_line_flags: DEFAULT_FLAGS,
    },
    RecipeSpec {
        dir: "coder7b",
        file: "pretrain_bf16.nsl",
        param_dtype: "bf16-sr",
        gemm_dtype: None,
        expects_peak_prints: false,
        run_line_flags: DEFAULT_FLAGS,
    },
    RecipeSpec {
        dir: "coder7b",
        file: "pretrain_prod.nsl",
        param_dtype: "bf16-sr",
        gemm_dtype: Some("mxfp8"),
        expects_peak_prints: true,
        run_line_flags: DEFAULT_FLAGS,
    },
];

fn read_model_file(dir: &str, file: &str) -> String {
    let p = repo_root().join("models").join(dir).join(file);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("cannot read {}: {e}", p.display()))
}

fn config_const(config: &str, name: &str, dir: &str) -> f64 {
    let needle = format!("const {name} = ");
    let line = config
        .lines()
        .find(|l| l.trim_start().starts_with(&needle))
        .unwrap_or_else(|| panic!("{dir}/config.nsl is missing `const {name}`"));
    line.trim_start()
        .strip_prefix(&needle)
        .unwrap()
        .split('#')
        .next()
        .unwrap()
        .trim()
        .parse::<f64>()
        .unwrap_or_else(|e| panic!("{dir}/config.nsl: `{name}` is not numeric: {e}"))
}

fn extract_paren_block(src: &str, anchor: &str, ctx: &str) -> String {
    let start = src
        .find(anchor)
        .unwrap_or_else(|| panic!("{ctx}: missing `{anchor}`"));
    let rest = &src[start + anchor.len()..];
    let mut depth = 1usize;
    let mut end = None;
    for (idx, ch) in rest.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    end = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let body = &rest[..end.unwrap_or_else(|| panic!("{ctx}: unclosed `{anchor}`"))];
    body.lines()
        .map(|l| l.split('#').next().unwrap_or(l).trim())
        .collect::<Vec<_>>()
        .join(" ")
}

fn kwarg_str<'a>(block: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("{key}=");
    let pos = block.find(&needle)?;
    let rest = block[pos + needle.len()..].trim_start();
    if let Some(q) = rest.strip_prefix('"') {
        let end = q.find('"')?;
        return Some(&q[..end]);
    }
    let end = rest
        .find(|c: char| matches!(c, ',' | ')' | ' '))
        .unwrap_or(rest.len());
    Some(&rest[..end])
}

fn kwarg_f64(block: &str, key: &str, ctx: &str) -> f64 {
    let raw = kwarg_str(block, key)
        .unwrap_or_else(|| panic!("{ctx}: missing `{key}=` in `{block}`"));
    raw.parse::<f64>()
        .unwrap_or_else(|e| panic!("{ctx}: `{key}={raw}` is not numeric: {e}"))
}

fn documented_run_flags(src: &str, ctx: &str) -> Vec<String> {
    let mut collecting = false;
    let mut combined = String::new();
    for line in src.lines() {
        let t = line.trim();
        if t.starts_with("# RUN") {
            collecting = true;
            continue;
        }
        if collecting {
            if let Some(comment) = t.strip_prefix('#') {
                let c = comment.trim();
                if c.is_empty() && !combined.is_empty() {
                    break;
                }
                combined.push(' ');
                combined.push_str(c.trim_end_matches('\\').trim());
            } else {
                break;
            }
        }
    }
    assert!(
        combined.contains("--source-ad"),
        "{ctx}: header `# RUN` block must include `--source-ad`: `{combined}`"
    );
    let mut flags: Vec<String> = combined
        .split_whitespace()
        .filter(|tok| tok.starts_with("--") && *tok != "--source-ad")
        .map(String::from)
        .collect();
    flags.sort();
    flags
}

#[test]
fn every_production_recipe_has_a_row_in_the_table() {
    let root = repo_root();
    let mut found = Vec::new();
    for entry in std::fs::read_dir(root.join("models")).unwrap().flatten() {
        let p = entry.path();
        if !p.is_dir() {
            continue;
        }
        let dir_name = p.file_name().unwrap().to_string_lossy().to_string();
        if !dir_name.starts_with("coder") || dir_name == "coder-rl" {
            continue;
        }
        for fname in ["pretrain_bf16.nsl", "pretrain_prod.nsl"] {
            if p.join(fname).exists() {
                found.push(format!("{dir_name}/{fname}"));
            }
        }
    }
    found.sort();

    let mut covered: Vec<String> = RECIPES
        .iter()
        .map(|r| format!("{}/{}", r.dir, r.file))
        .collect();
    covered.sort();

    assert_eq!(
        found, covered,
        "every coder{{50m,500m,1b,7b}}/pretrain_{{bf16,prod}}.nsl must appear in RECIPES"
    );
}

#[test]
fn all_v3_pretrain_recipes_agree_with_config_and_v3_contract() {
    for r in RECIPES {
        let ctx = format!("{}/{}", r.dir, r.file);
        let cfg = read_model_file(r.dir, "config.nsl");
        let src = read_model_file(r.dir, r.file);

        // 1. No machine-specific absolute paths anywhere.
        for banned in ["/home/", "/Users/", "C:/", "C:\\", "/mnt/"] {
            assert!(
                !src.contains(banned) && !cfg.contains(banned),
                "{ctx}: hardcoded machine path `{banned}` forbidden"
            );
        }

        // 2. DataLoader before train( — v3 corpus, packing=true, pack_separator=32752.
        let before_train = src
            .split("\ntrain(")
            .next()
            .unwrap_or_else(|| panic!("{ctx}: missing `train(`"));
        let loader_block = extract_paren_block(
            &before_train[before_train.rfind("DataLoader(").unwrap_or_else(|| panic!("{ctx}: missing training DataLoader"))..],
            "DataLoader(",
            &ctx,
        );
        let batch_size = kwarg_f64(&loader_block, "batch_size", &ctx);
        let seq_len = kwarg_f64(&loader_block, "seq_len", &ctx);
        assert_eq!(batch_size, config_const(&cfg, "PRETRAIN_BATCH_SIZE", r.dir), "{ctx}: batch_size drift");
        assert_eq!(seq_len, config_const(&cfg, "PRETRAIN_SEQ_LEN", r.dir), "{ctx}: seq_len drift");
        assert_eq!(kwarg_str(&loader_block, "shuffle"), Some("true"), "{ctx}: training loader must shuffle=true");
        assert_eq!(kwarg_str(&loader_block, "packing"), Some("true"), "{ctx}: v3 recipe must enable packing=true");
        assert_eq!(
            kwarg_f64(&loader_block, "pack_separator", &ctx),
            config_const(&cfg, "EOS_TOKEN_ID", r.dir),
            "{ctx}: pack_separator must match EOS_TOKEN_ID (32752)"
        );

        // 3. train(...) header: accum, clip, precision, param_dtype, gemm_dtype, schedule_unit.
        let train_block = extract_paren_block(&src[src.find("\ntrain(").unwrap()..], "train(", &ctx);
        let accum = kwarg_f64(&train_block, "grad_accumulation", &ctx);
        assert_eq!(accum, config_const(&cfg, "PRETRAIN_GRAD_ACCUM", r.dir), "{ctx}: grad_accumulation drift");
        assert_eq!(
            batch_size * seq_len * accum,
            config_const(&cfg, "PRETRAIN_TOKENS_PER_STEP", r.dir),
            "{ctx}: batch*seq*accum != PRETRAIN_TOKENS_PER_STEP"
        );
        assert_eq!(kwarg_f64(&train_block, "grad_clip", &ctx), config_const(&cfg, "PRETRAIN_GRAD_CLIP", r.dir), "{ctx}: grad_clip drift");
        assert_eq!(kwarg_str(&train_block, "schedule_unit"), Some("optimizer_step"), "{ctx}: must use optimizer_step schedule_unit");
        assert_eq!(kwarg_str(&train_block, "precision"), Some("bf16"), "{ctx}: must declare precision=\"bf16\"");
        assert_eq!(kwarg_str(&train_block, "param_dtype"), Some(r.param_dtype), "{ctx}: param_dtype mismatch");
        assert_eq!(kwarg_str(&train_block, "gemm_dtype"), r.gemm_dtype, "{ctx}: gemm_dtype mismatch");

        // 4. Optimizer: AdamW + no_decay=["vector"] + first_moment_dtype="bf16".
        let opt_block = extract_paren_block(&src, "AdamW(", &ctx);
        assert_eq!(kwarg_f64(&opt_block, "lr", &ctx), config_const(&cfg, "PRETRAIN_LR", r.dir), "{ctx}: lr drift");
        assert_eq!(kwarg_f64(&opt_block, "weight_decay", &ctx), config_const(&cfg, "PRETRAIN_WEIGHT_DECAY", r.dir), "{ctx}: wd drift");
        assert_eq!(kwarg_f64(&opt_block, "beta1", &ctx), config_const(&cfg, "PRETRAIN_BETA1", r.dir), "{ctx}: beta1 drift");
        assert_eq!(kwarg_f64(&opt_block, "beta2", &ctx), config_const(&cfg, "PRETRAIN_BETA2", r.dir), "{ctx}: beta2 drift");
        assert!(opt_block.contains("no_decay=[\"vector\"]"), "{ctx}: AdamW must set no_decay=[\"vector\"]");
        assert_eq!(kwarg_str(&opt_block, "first_moment_dtype"), Some("bf16"), "{ctx}: AdamW must set first_moment_dtype=\"bf16\"");

        // 5. WSD scheduler agreement & warmup + decay <= total.
        let sched_block = extract_paren_block(&src, "warmup_stable_decay(", &ctx);
        let ws = kwarg_f64(&sched_block, "warmup_steps", &ctx);
        let ts = kwarg_f64(&sched_block, "total_steps", &ctx);
        let ds = kwarg_f64(&sched_block, "decay_steps", &ctx);
        let ml = kwarg_f64(&sched_block, "min_lr", &ctx);
        assert_eq!(ws, config_const(&cfg, "PRETRAIN_WARMUP_STEPS", r.dir), "{ctx}: warmup_steps drift");
        assert_eq!(ts, config_const(&cfg, "PRETRAIN_TOTAL_STEPS", r.dir), "{ctx}: total_steps drift");
        assert_eq!(ds, config_const(&cfg, "PRETRAIN_DECAY_STEPS", r.dir), "{ctx}: decay_steps drift");
        assert_eq!(ml, config_const(&cfg, "PRETRAIN_MIN_LR", r.dir), "{ctx}: min_lr drift");
        assert!(ws + ds <= ts, "{ctx}: warmup_steps + decay_steps must be <= total_steps");

        // 6. Step body uses forward_train_packed + @fused_lm_ce; v3 corpus paths & @no_grad dual val.
        assert!(src.contains("forward_train_packed("), "{ctx}: must call forward_train_packed");
        assert!(src.contains("@fused_lm_ce("), "{ctx}: must decorate train with @fused_lm_ce");
        assert!(src.contains("@no_grad\nfn eval_val_split"), "{ctx}: validation must run under @no_grad");
        assert!(src.contains("../../data/tokens/v3/pretrain_train.bin"), "{ctx}: must load v3 pretrain_train.bin");
        assert!(src.contains("../../data/tokens/v3/stack_val.bin"), "{ctx}: must load v3 stack_val.bin");
        assert!(src.contains("../../data/tokens/v3/web_val.bin"), "{ctx}: must load v3 web_val.bin");
        assert!(src.contains("print(\"VAL_LOSS_STACK\")"), "{ctx}: must print VAL_LOSS_STACK");
        assert!(src.contains("print(\"VAL_LOSS_WEB\")"), "{ctx}: must print VAL_LOSS_WEB");

        if r.expects_peak_prints {
            for label in ["PEAK_BYTES", "PEAK_WEIGHTS", "PEAK_OPTIM_M", "PEAK_OPTIM_V", "PEAK_ACTIVATIONS"] {
                assert!(src.contains(label), "{ctx}: prod recipe must print {label}");
            }
        }

        // 7. RUN block flags agree with run_line_flags in both directions.
        let mut want: Vec<String> = r.run_line_flags.iter().map(|s| s.to_string()).collect();
        want.sort();
        assert_eq!(
            documented_run_flags(&src, &ctx),
            want,
            "{ctx}: header `# RUN` flags drifted from table"
        );
    }
}

#[test]
fn all_v3_pretrain_recipes_build_under_documented_flags_and_refuse_tape_ad() {
    let root = repo_root();
    let tmp = tempfile::tempdir().unwrap();

    for r in RECIPES {
        let dir = root.join("models").join(r.dir);
        let prog = dir.join(r.file);
        let ctx = format!("{}/{}", r.dir, r.file);

        // 1. Source-AD build with exact documented flags must succeed.
        let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_nsl"));
        cmd.args(["build", "--source-ad", IGNORE_PIN])
            .args(r.run_line_flags)
            .arg(&prog)
            .args(["--emit-obj", "-o"])
            .arg(tmp.path().join(format!("{}_{}.o", r.dir, r.file)))
            .current_dir(&dir)
            .env("NSL_STDLIB_PATH", root.join("stdlib"));
        let out = cmd.output().expect("spawn nsl build");
        assert!(
            out.status.success(),
            "{ctx}: failed to build under documented --source-ad flags:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );

        // 2. Tape-AD build (no --source-ad) must refuse because precision="bf16" requires --source-ad.
        let tape = std::process::Command::new(env!("CARGO_BIN_EXE_nsl"))
            .args(["build", IGNORE_PIN])
            .arg(&prog)
            .args(["--emit-obj", "-o"])
            .arg(tmp.path().join(format!("{}_{}_tape.o", r.dir, r.file)))
            .current_dir(&dir)
            .env("NSL_STDLIB_PATH", root.join("stdlib"))
            .output()
            .expect("spawn nsl build (tape)");
        assert!(
            !tape.status.success(),
            "{ctx}: precision=\"bf16\" must refuse tape-AD build without --source-ad"
        );
        let stderr = String::from_utf8_lossy(&tape.stderr);
        assert!(
            stderr.contains("--source-ad"),
            "{ctx}: tape-AD refusal should name --source-ad:\n{stderr}"
        );
    }
}

#[test]
fn grad_clip_is_planned_and_layerwise_accum_still_refuses() {
    let root = repo_root();
    let tmp = tempfile::tempdir().unwrap();

    for dir_name in ["coder50m", "coder500m", "coder1b", "coder7b"] {
        let dir = root.join("models").join(dir_name);
        let prog = dir.join("pretrain_prod.nsl");

        // `nsl check --training-report` must confirm two_phase_clip is planned.
        let rep = std::process::Command::new(env!("CARGO_BIN_EXE_nsl"))
            .args(["check", "--training-report"])
            .arg(&prog)
            .current_dir(&dir)
            .env("NSL_STDLIB_PATH", root.join("stdlib"))
            .output()
            .expect("spawn nsl check --training-report");
        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&rep.stdout),
            String::from_utf8_lossy(&rep.stderr)
        );
        assert!(rep.status.success(), "{dir_name}: training-report failed:\n{combined}");
        assert!(
            combined
                .lines()
                .any(|l| l.trim().starts_with("two_phase_clip:") && l.trim().ends_with("true")),
            "{dir_name}: expected two_phase_clip: true in training report:\n{combined}"
        );

        // `--layerwise-accum` must refuse a recipe declaring grad_clip.
        let refu = std::process::Command::new(env!("CARGO_BIN_EXE_nsl"))
            .args(["build", "--source-ad", "--layerwise-accum", IGNORE_PIN])
            .arg(&prog)
            .args(["--emit-obj", "-o"])
            .arg(tmp.path().join(format!("{dir_name}_lw.o")))
            .current_dir(&dir)
            .env("NSL_STDLIB_PATH", root.join("stdlib"))
            .output()
            .expect("spawn nsl build --layerwise-accum");
        assert!(
            !refu.status.success(),
            "{dir_name}: --layerwise-accum must refuse grad_clip"
        );
    }
}

#[test]
fn the_1b_endurance_template_type_checks_after_the_harness_rewrites() {
    let root = repo_root();
    let tmpl = read_model_file("coder1b", "pretrain_1b2048.nsl");
    let rewritten = tmpl
        .replace("B2048_TOKENS_PATH", "../../data/tokens/v3/pretrain_train.bin")
        .replace("B2048_CKPT_ARGS", "");
    let tmp = tempfile::tempdir().unwrap();
    let out_nsl = tmp.path().join("pretrain_1b2048_inst.nsl");
    std::fs::write(&out_nsl, rewritten).unwrap();

    let out = std::process::Command::new(env!("CARGO_BIN_EXE_nsl"))
        .arg("check")
        .arg(&out_nsl)
        .current_dir(root.join("models/coder1b"))
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl check on 1b2048");
    assert!(
        out.status.success(),
        "pretrain_1b2048.nsl failed type-check after harness substitution:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}
