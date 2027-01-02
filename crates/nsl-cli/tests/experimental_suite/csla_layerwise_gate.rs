//! CSLA Stage-2 (D1a) — window-buffered schedule parity gates.
//!
//! `--layerwise-accum` restructures the FASE-Deferred training loop: the N
//! micro-batches of each accumulation window run their forwards first (saving
//! only the adjoint-read primal values + batch dicts), then the backward
//! phase replays the whole window through a runtime loop over the buffered
//! micro-batches. The transformation must be BIT-EXACT vs the interleaved
//! `--checkpoint-blocks` baseline: same kernels, same inputs, same
//! per-parameter accumulation order (micro-batch ascending), so the loss
//! stream and the saved model bytes must match at full precision.
//!
//! Gate discipline (campaign standard):
//!   - baseline arm FIRST, run TWICE (run-to-run determinism probe);
//!   - anti-vacuity via the NSL_CSLA_COUNTER=1 atexit report — the layerwise
//!     arm must report EXACTLY the expected number of window-backward phases
//!     and the baseline must report 0, so a silently-inert flag can't pass;
//!   - CCR must not have declined ("running without checkpointing");
//!   - refusal cases assert the loud errors, not silent fallbacks.
//!
//! Window-semantics coverage:
//!   - `csla_parity_ffn_cpu`: 13 micro-batches, N=2, epochs=1 -> 6 windows +
//!     a TRAILING PARTIAL WINDOW (teardown sweep; tail must not step);
//!   - `csla_parity_ffn_cpu_epoch_straddle`: epochs=2 -> window 7 spans the
//!     epoch boundary (global step counter, DataLoader reset between);
//!   - GPU twins (#[ignore]) + the packed-GQA composition (per-micro-batch
//!     packing-metadata re-install on the replay path).

#[path = "../support/nested_cargo.rs"]
mod nested_cargo;

use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn fixture_src(name: &str) -> String {
    std::fs::read_to_string(repo_root().join("crates/nsl-cli/tests/fixtures").join(name))
        .unwrap_or_else(|_| panic!("{name} fixture missing"))
}

fn program(fixture: &str, gpu: bool, save_path: &Path, rewrites: &[(&str, &str)]) -> String {
    let mut src = fixture_src(fixture);
    if gpu {
        assert!(src.contains("# GPU_PLACEMENT"));
        src = src.replace("# GPU_PLACEMENT", "m.to(cuda)");
    }
    assert!(src.contains("CSLA_SAVE_PATH"));
    src = src.replace(
        "CSLA_SAVE_PATH",
        &save_path.display().to_string().replace('\\', "/"),
    );
    for (from, to) in rewrites {
        assert!(src.contains(from), "rewrite marker '{from}' missing");
        src = src.replace(from, to);
    }
    src
}

struct RunOutput {
    loss_stream: String,
    stdout: String,
    stderr: String,
    success: bool,
}

/// A NaN or infinite loss (printed `NaN` / `inf` / `-inf`) is a FAILURE. Every
/// gate in this file compares loss streams as text (and saved models as
/// bytes), and two arms that both went NaN match exactly — so every run is
/// checked here, as its stream is collected, rather than at each comparison.
fn assert_finite_loss_line(tag: &str, line: &str) {
    let lower = line.to_ascii_lowercase();
    assert!(
        !lower.contains("nan") && !lower.contains("inf"),
        "non-finite loss in the loss stream (tag={tag}): {line:?}"
    );
}

fn run_program(source: &str, tag: &str, cuda: bool, deterministic: bool, extra_args: &[&str]) -> RunOutput {
    run_program_env(source, tag, cuda, deterministic, extra_args, &[])
}

fn run_program_env(
    source: &str,
    tag: &str,
    cuda: bool,
    deterministic: bool,
    extra_args: &[&str],
    envs: &[(&str, &str)],
) -> RunOutput {
    let root = repo_root();
    let tmp = std::env::temp_dir().join(format!("nsl_csla_gate_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let prog = tmp.join("csla_gate.nsl");
    std::fs::write(&prog, source).unwrap();

    let mut cmd = nested_cargo::command();
    cmd.arg("run").arg("-q");
    if cuda {
        cmd.args(["--features", "cuda"]);
    }
    cmd.arg("--manifest-path")
        .arg(root.join("Cargo.toml"))
        .args(["-p", "nsl-cli", "--features", if cfg!(feature = "cuda") { "cuda" } else { "" }, "--", "run", "--source-ad"]);
    if deterministic {
        cmd.arg("--deterministic");
    }
    cmd.args(extra_args)
        .arg(&prog)
        .current_dir(&tmp)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        // A run that ends inside an accumulation window: the interleaved
        // schedule steps once more on what the window holds, and the
        // layer-major schedule (`--layerwise-accum`) cannot. The fixtures
        // here end one micro-batch into a window, and the comparisons are
        // of the windows both schedules run, so every arm is compiled with
        // that last step off. (It has its own gate,
        // `accumulation_full_buffer_gate.rs`.)
        .env("NSL_FASE_FLUSH_TAIL", "0")
        // Anti-vacuity counter report on every arm; deterministic embedding
        // scatter for the CPU cases (harmless there, load-bearing on GPU
        // EmbedCpu-style runs).
        .env("NSL_CSLA_COUNTER", "1")
        .env("NSL_WS_COUNTER", "1")
        // The capacity-aware residency policy would PIN these small fixtures
        // resident on any roomy card, taking the transfer counts this file
        // asserts to zero. The weight-stream arms here test the STREAMING
        // MACHINERY, so the policy is pinned off — otherwise the gate's
        // expected counts would depend on the host card's VRAM. Set BEFORE
        // the caller's `envs` loop so an individual arm can still override it
        // (the residency gate does exactly that).
        .env("NSL_WS_RESIDENT", "0")
        .env("NSL_EMBEDDING_BWD_CPU", "1");
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let output = cmd.output().expect("spawn nsl run");
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();

    let mut loss_stream = String::new();
    let mut in_stream = false;
    for line in stdout.lines() {
        match line.trim() {
            "LOSS_STREAM_BEGIN" => in_stream = true,
            "LOSS_STREAM_END" => in_stream = false,
            l if in_stream => {
                assert_finite_loss_line(tag, l);
                loss_stream.push_str(l);
                loss_stream.push('\n');
            }
            _ => {}
        }
    }
    RunOutput {
        loss_stream,
        stdout,
        stderr,
        success: output.status.success(),
    }
}

/// Parse the number between SDPA_FUSED_BEGIN/END markers (bare integer).
fn sdpa_fused_count(out: &RunOutput) -> Option<i64> {
    let mut in_block = false;
    for line in out.stdout.lines() {
        match line.trim() {
            "SDPA_FUSED_BEGIN" => in_block = true,
            "SDPA_FUSED_END" => in_block = false,
            l if in_block => {
                let cleaned = l.trim().trim_start_matches("tensor([").trim_end_matches("])");
                if let Ok(v) = cleaned.parse::<f64>() {
                    return Some(v as i64);
                }
            }
            _ => {}
        }
    }
    None
}

/// Parse `[weight-stream] uploads: N evicts: M writeback: W`.
fn ws_counts(stderr: &str) -> (i64, i64, i64) {
    let rest = stderr
        .lines()
        .find_map(|l| l.strip_prefix("[weight-stream] uploads: "))
        .expect("NSL_WS_COUNTER report missing");
    let mut it = rest.split(" evicts: ");
    let uploads: i64 = it.next().unwrap().trim().parse().unwrap();
    let mut it2 = it.next().unwrap().split(" writeback: ");
    let evicts: i64 = it2.next().unwrap().trim().parse().unwrap();
    // The line now carries trailing " registered: N ptr_moves: M" fields, so
    // take only the first whitespace-delimited token as the writeback count.
    let writeback: i64 = it2
        .next()
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    (uploads, evicts, writeback)
}

/// Parse the `registered: R` and `ptr_moves: M` suffix of the weight-stream
/// counter line (added by the P0.1 view gate: per-param pointer-movement
/// evidence — a registered param had its device storage freed+reallocated; a
/// view-rooted excluded param never registers, so its pointer stays put).
fn ws_ptr_counts(stderr: &str) -> (i64, i64) {
    let line = stderr
        .lines()
        .find(|l| l.starts_with("[weight-stream] uploads: "))
        .expect("NSL_WS_COUNTER report missing");
    let reg = line
        .split("registered: ")
        .nth(1)
        .and_then(|r| r.split_whitespace().next())
        .and_then(|s| s.parse().ok())
        .expect("registered count missing");
    let moves = line
        .split("ptr_moves: ")
        .nth(1)
        .and_then(|r| r.split_whitespace().next())
        .and_then(|s| s.parse().ok())
        .expect("ptr_moves count missing");
    (reg, moves)
}

/// Parse the bare integer between `<TAG>_BEGIN` / `<TAG>_END` stdout markers.
fn marker_i64(stdout: &str, tag: &str) -> Option<i64> {
    let begin = format!("{tag}_BEGIN");
    let end = format!("{tag}_END");
    let mut in_block = false;
    for line in stdout.lines() {
        let t = line.trim();
        if t == begin {
            in_block = true;
        } else if t == end {
            in_block = false;
        } else if in_block && let Ok(v) = t.parse::<f64>() {
            return Some(v as i64);
        }
    }
    None
}

/// Parse the `[csla] window backward phases: N` atexit report.
fn window_phase_count(stderr: &str) -> Option<i64> {
    stderr
        .lines()
        .find_map(|l| l.strip_prefix("[csla] window backward phases: "))
        .and_then(|n| n.trim().parse::<i64>().ok())
}

/// Parse the `[ccr] per-segment early-free: N interior value(s) ...`
/// compile-time witness (same parser as `ccr_segment_early_free_gate.rs`).
/// `None` = the forward did not free per segment.
fn witness_count(stderr: &str) -> Option<usize> {
    let line = stderr
        .lines()
        .find(|l| l.contains("per-segment early-free"))?;
    line.split(':')
        .nth(1)?
        .trim()
        .split(' ')
        .next()?
        .parse()
        .ok()
}

/// D1: the layerwise forward frees each block's interiors at the block's
/// end. Before the fix it never did (every interior lived to the end of each
/// micro-batch's forward: +10 GiB at Coder-500M, OOM at 1B), and a parity
/// gate cannot see that — both arms agree either way.
fn assert_frees_per_segment(tag: &str, out: &RunOutput) {
    let n = witness_count(&out.stderr).unwrap_or_else(|| {
        panic!(
            "{tag}: no `[ccr] per-segment early-free` witness — the layerwise \
             forward is not freeing block interiors per segment:\n{}",
            out.stderr
        )
    });
    assert!(
        n > 0,
        "{tag}: the per-segment early-free freed nothing:\n{}",
        out.stderr
    );
}

/// The parity core: baseline (`--checkpoint-blocks`) twice as a determinism
/// probe, then the layerwise arm; bit-exact loss stream + model bytes when
/// the environment is deterministic; exact window-phase count both arms.
fn parity_case(
    fixture: &str,
    cuda: bool,
    deterministic: bool,
    tag: &str,
    rewrites: &[(&str, &str)],
    common_args: &[&str],
    expected_windows: i64,
) {
    parity_case_with_schedule(
        fixture,
        cuda,
        deterministic,
        tag,
        rewrites,
        common_args,
        expected_windows,
        None,
    );
}

/// `expected_schedule`: the exact `[csla] layer-major schedule: ...` stderr
/// line (D1b anti-vacuity — proves the k-range layer-major shape engaged,
/// not a degenerate all-epilogue schedule that would replicate D1a).
#[allow(clippy::too_many_arguments)]
fn parity_case_with_schedule(
    fixture: &str,
    cuda: bool,
    deterministic: bool,
    tag: &str,
    rewrites: &[(&str, &str)],
    common_args: &[&str],
    expected_windows: i64,
    expected_schedule: Option<&str>,
) -> (RunOutput, RunOutput) {
    let tmp = std::env::temp_dir().join(format!("nsl_csla_saves_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let save_a = tmp.join("base_a.nslm");
    let save_b = tmp.join("base_b.nslm");
    let save_c = tmp.join("csla.nslm");

    // 1. Baseline determinism probe (two identical runs, baseline arm first).
    let base_a = run_program(
        &program(fixture, cuda, &save_a, rewrites),
        &format!("{tag}_a"),
        cuda,
        deterministic,
        &[&["--checkpoint-blocks"], common_args].concat(),
    );
    assert!(base_a.success, "baseline run A failed:\n{}", base_a.stderr);
    let base_b = run_program(
        &program(fixture, cuda, &save_b, rewrites),
        &format!("{tag}_b"),
        cuda,
        deterministic,
        &[&["--checkpoint-blocks"], common_args].concat(),
    );
    assert!(base_b.success, "baseline run B failed:\n{}", base_b.stderr);
    let bytes_a = std::fs::read(&save_a).expect("baseline A model_save missing");
    let bytes_b = std::fs::read(&save_b).expect("baseline B model_save missing");
    let env_deterministic = bytes_a == bytes_b && base_a.loss_stream == base_b.loss_stream;

    // Baseline must never enter the window backward.
    assert_eq!(
        window_phase_count(&base_a.stderr),
        Some(0),
        "baseline arm reported csla window phases != 0:\n{}",
        base_a.stderr
    );

    // 2. Layerwise arm.
    let csla = run_program(
        &program(fixture, cuda, &save_c, rewrites),
        &format!("{tag}_c"),
        cuda,
        deterministic,
        &[&["--checkpoint-blocks", "--layerwise-accum"], common_args].concat(),
    );
    assert!(csla.success, "--layerwise-accum run failed:\n{}", csla.stderr);
    assert!(
        !csla.stderr.contains("running without checkpointing"),
        "CCR declined under --layerwise-accum (should have been a hard error):\n{}",
        csla.stderr
    );
    assert_frees_per_segment(tag, &csla);
    // Anti-vacuity: the window backward fired exactly once per complete
    // accumulation window (trailing partial windows never fire; the
    // baseline arm drops the same tail because the harness compiles it
    // with NSL_FASE_FLUSH_TAIL=0).
    assert_eq!(
        window_phase_count(&csla.stderr),
        Some(expected_windows),
        "csla arm window-phase count != expected {expected_windows}:\n{}",
        csla.stderr
    );
    // D1b anti-vacuity: the layer-major schedule shape itself.
    if let Some(sched) = expected_schedule {
        assert!(
            csla.stderr.contains(sched),
            "expected layer-major schedule line '{sched}' in:\n{}",
            csla.stderr
        );
    }
    let bytes_c = std::fs::read(&save_c).expect("csla model_save missing");

    if env_deterministic {
        assert_eq!(
            base_a.loss_stream, csla.loss_stream,
            "loss stream diverged under --layerwise-accum (must be bit-exact)"
        );
        assert!(
            bytes_a == bytes_c,
            "saved model bytes diverged under --layerwise-accum (must be bit-exact)"
        );
    } else {
        eprintln!(
            "[csla-parity] WARNING: baseline is not run-to-run deterministic \
             in this environment ({tag}); falling back to loss-prefix comparison"
        );
        let first_a = base_a.loss_stream.lines().next().unwrap_or("");
        let first_c = csla.loss_stream.lines().next().unwrap_or("");
        assert_eq!(
            first_a, first_c,
            "first loss (pure forward on deterministic init) must still match"
        );
    }
    (base_a, csla)
}

/// CPU gate — 6 complete windows + a trailing partial window (13 micro-
/// batches, N=2): exercises the save/replay machinery AND the teardown sweep.
#[test]
fn csla_parity_ffn_cpu() {
    let (base, csla) = parity_case_with_schedule(
        "csla_layerwise_ffn.nsl",
        false,
        false,
        "ffn_cpu",
        &[],
        &[],
        6,
        Some("[csla] layer-major schedule: 3 ranges, 6 layer-grouped params, 2 epilogue params"),
    );
    // The thirteenth micro-batch is not applied by either arm, and each
    // says so, with its own reason: the window schedule cannot step on a
    // partial window, and the baseline was compiled not to (see the note
    // at `NSL_FASE_FLUSH_TAIL` in `run_program_env`).
    const DROPPED: &str = "training ended 1 micro-batch(es) into a gradient-accumulation window of 2";
    assert!(
        csla.stderr.contains(DROPPED) && csla.stderr.contains("--layerwise-accum replays whole windows only"),
        "the layerwise arm did not report its dropped micro-batch:\n{}",
        csla.stderr
    );
    assert!(
        base.stderr.contains(DROPPED) && base.stderr.contains("NSL_FASE_FLUSH_TAIL=0"),
        "the baseline arm did not report its dropped micro-batch:\n{}",
        base.stderr
    );
}

/// CPU gate — loss tensor READ BY THE ADJOINT (review M2): tanh's backward
/// reads its own output, so wrapping the loss in tanh() makes the loss VarId
/// a window-buffered import and engages the loss_slot machinery (b<N-1 skip
/// in the replay loop + the should_step-conditional per-iteration free) that
/// the cross_entropy fixtures never touch.
#[test]
fn csla_parity_ffn_cpu_loss_read_by_adjoint() {
    parity_case(
        "csla_layerwise_ffn.nsl",
        false,
        false,
        "ffn_loss_read",
        &[(
            "let loss = cross_entropy(flat_logits, flat_labels)",
            "let loss = tanh(cross_entropy(flat_logits, flat_labels))",
        )],
        &[],
        6,
    );
}

/// CPU gate — epochs=2: 26 micro-batches -> 13 windows, one of which spans
/// the epoch boundary (buffered saves from epoch 1's tail + epoch 2's head).
#[test]
fn csla_parity_ffn_cpu_epoch_straddle() {
    parity_case(
        "csla_layerwise_ffn.nsl",
        false,
        false,
        "ffn_straddle",
        &[("epochs=1", "epochs=2")],
        &[],
        13,
    );
}

/// Parse `[ccr] backward: R freed interior(s) recomputed, S read for shape
/// only and U not read (...); K saved tensor(s) released early` into
/// (R, S, U, K).
fn ccr_backward_counts(stderr: &str) -> Option<(usize, usize, usize, usize)> {
    let line = stderr.lines().find(|l| l.contains("[ccr] backward: "))?;
    let nums: Vec<usize> = line
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect();
    match nums[..] {
        [r, s, u, k] => Some((r, s, u, k)),
        _ => None,
    }
}

/// D1 kill-switch parity, CPU, both checkpoint policies. The layerwise
/// schedule with the per-segment early-free (the default) against the same
/// schedule under `NSL_CCR_SEGMENT_FREE=0` (one post-forward free list, no
/// shape stubs, nothing released) must be byte-identical — losses and saved
/// model — under `--deterministic`. The per-segment free moves WHEN block
/// interiors return to the allocator, and replaces the backward's shape-only
/// reads with stubs the window buffers per micro-batch; a value change means
/// a freed or an unbuffered value was read during the replay.
#[test]
fn csla_per_segment_free_is_bit_exact_with_the_kill_switch_cpu() {
    let tmp = std::env::temp_dir().join(format!("nsl_csla_segfree_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    for (policy, extra) in [
        ("blocks", &[][..]),
        ("selective", &["--checkpoint-selective"][..]),
    ] {
        let save_on = tmp.join(format!("{policy}_on.nslm"));
        let save_off = tmp.join(format!("{policy}_off.nslm"));
        let args = [&["--checkpoint-blocks", "--layerwise-accum"][..], extra].concat();
        let on = run_program(
            &program("csla_layerwise_ffn.nsl", false, &save_on, &[]),
            &format!("segfree_on_{policy}"),
            false,
            true,
            &args,
        );
        assert!(
            on.success,
            "{policy}: per-segment-free run failed:\n{}",
            on.stderr
        );
        assert_frees_per_segment(policy, &on);
        assert_eq!(
            window_phase_count(&on.stderr),
            Some(6),
            "{policy}:\n{}",
            on.stderr
        );
        // Anti-vacuity for the window side: the run must have made shape
        // stubs (the `h + f` residual add reads `f` for its shape) and, under
        // the selective policy, released a kept save — the two things the
        // kill switch turns off. Without them this parity would hold
        // vacuously for the buffering it exists to check.
        let (_, shape_only, _, released) = ccr_backward_counts(&on.stderr)
            .unwrap_or_else(|| panic!("{policy}: no `[ccr] backward:` line:\n{}", on.stderr));
        assert!(
            shape_only + released > 0,
            "{policy}: no shape stub was made:\n{}",
            on.stderr
        );

        let off = run_program_env(
            &program("csla_layerwise_ffn.nsl", false, &save_off, &[]),
            &format!("segfree_off_{policy}"),
            false,
            true,
            &args,
            &[("NSL_CCR_SEGMENT_FREE", "0")],
        );
        assert!(
            off.success,
            "{policy}: kill-switch run failed:\n{}",
            off.stderr
        );
        assert!(
            witness_count(&off.stderr).is_none(),
            "{policy}: NSL_CCR_SEGMENT_FREE=0 must lower the post-forward list, \
             but the per-segment witness appeared:\n{}",
            off.stderr
        );
        assert_eq!(
            ccr_backward_counts(&off.stderr).map(|(_, s, _, k)| (s, k)),
            Some((0, 0)),
            "{policy}: the kill switch must make no stub and release nothing:\n{}",
            off.stderr
        );
        assert_eq!(
            window_phase_count(&off.stderr),
            Some(6),
            "{policy}:\n{}",
            off.stderr
        );

        assert!(
            !on.loss_stream.is_empty(),
            "{policy}: no losses captured:\n{}",
            on.stdout
        );
        assert_eq!(
            on.loss_stream, off.loss_stream,
            "{policy}: the per-segment free changed the loss stream under --layerwise-accum"
        );
        let (bytes_on, bytes_off) = (
            std::fs::read(&save_on).expect("per-segment-free model_save missing"),
            std::fs::read(&save_off).expect("kill-switch model_save missing"),
        );
        assert!(
            bytes_on == bytes_off,
            "{policy}: the per-segment free changed the saved model under --layerwise-accum"
        );
    }
}

/// GPU twin of the FFN gate under `--deterministic` (M46 kernels).
/// `cargo test -p nsl-cli --features cuda --test csla_layerwise_gate -- --ignored`
#[test]
#[ignore = "requires CUDA GPU"]
fn csla_parity_ffn_gpu() {
    parity_case_with_schedule(
        "csla_layerwise_ffn.nsl",
        true,
        true,
        "ffn_gpu",
        &[],
        &[],
        6,
        Some("[csla] layer-major schedule: 3 ranges, 6 layer-grouped params, 2 epilogue params"),
    );
}

/// Packed-GQA composition, CPU: buffered packed-batch dict state
/// (segment_ids / position_ids / input_ids per micro-batch), the per-b
/// packing-registry re-install, and the packed EmbeddingBackward reading
/// buffered input_ids at replay time. CPU because attention-on-CUDA is
/// refused in D1a (review H2: the fused SDPA dispatch's logsumexp rides an
/// SSA side-band the replay cannot see) — the GPU arm is the refusal case
/// in csla_refusals; the D1b tape-carry restores GPU attention parity.
#[test]
fn csla_parity_packed_gqa_cpu() {
    parity_case_with_schedule(
        "csla_layerwise_packed_gqa.nsl",
        false,
        false,
        "packed_cpu",
        &[],
        // CPU compile target: the default "cuda" target emits the fused
        // SDPA dispatch table even for CPU-placed models, which the H2
        // refusal (correctly) rejects. Both arms share the target.
        &["--target", "cpu"],
        8,
        Some("[csla] layer-major schedule: 3 ranges, 16 layer-grouped params, 2 epilogue params"),
    );
}

/// GPU packed-GQA parity: the fused SDPA dispatch is emitted (head_dim=32
/// is in the variant table); the GQA form's expanded (strided) K/V declines
/// the fused launch at RUNTIME on both arms — parity of the
/// dispatch/decline plumbing. Under the Block checkpoint policy the SDPA
/// out is a recompute victim, so the LSE carry is INERT here (0 slots,
/// asserted) — the replay's recompute clone re-establishes the aux
/// side-band locally.
#[test]
#[ignore = "requires CUDA GPU"]
fn csla_parity_packed_gqa_gpu() {
    let (base, csla) = parity_case_with_schedule(
        "csla_layerwise_packed_gqa.nsl",
        true,
        true,
        "packed_gpu",
        &[],
        &[],
        8,
        Some("[csla] layer-major schedule: 3 ranges, 16 layer-grouped params, 2 epilogue params"),
    );
    assert!(
        csla.stderr.contains("[csla] lse tape-carry: 0 slots"),
        "expected the inert-carry marker under the Block policy:\n{}",
        csla.stderr
    );
    let base_n = sdpa_fused_count(&base).expect("SDPA_FUSED markers missing (baseline)");
    let csla_n = sdpa_fused_count(&csla).expect("SDPA_FUSED markers missing (csla)");
    assert_eq!(
        base_n, csla_n,
        "fused-launch counts diverged between arms (base {base_n} vs csla {csla_n})"
    );
}

/// GPU packed-MHA parity, Block policy — the RECOMPUTE path: kv_heads ==
/// heads gives contiguous K/V so the fused forward FIRES, but under
/// --checkpoint-blocks the SDPA out is a recompute victim: the replay's
/// spliced clone RE-LAUNCHES the fused forward per micro-batch and
/// re-establishes the Value-keyed aux locally (carry inert — 0 slots,
/// asserted). Launch-count equality across arms is structural (each clone
/// replays once per micro-batch = the baseline's once per iteration).
#[test]
#[ignore = "requires CUDA GPU"]
fn csla_parity_packed_mha_gpu_fused() {
    let (base, csla) = parity_case_with_schedule(
        "csla_layerwise_packed_gqa.nsl",
        true,
        true,
        "packed_mha_gpu",
        &[(
            "GroupedQueryAttention(64, 2, 1, 32, 0.0, 1024, 10000.0, 2)",
            "GroupedQueryAttention(64, 2, 2, 32, 0.0, 1024, 10000.0, 2)",
        )],
        &[],
        8,
        Some("[csla] layer-major schedule: 3 ranges, 16 layer-grouped params, 2 epilogue params"),
    );
    assert!(
        csla.stderr.contains("[csla] lse tape-carry: 0 slots"),
        "expected the inert-carry marker under the Block policy:\n{}",
        csla.stderr
    );
    let base_n = sdpa_fused_count(&base).expect("SDPA_FUSED markers missing (baseline)");
    let csla_n = sdpa_fused_count(&csla).expect("SDPA_FUSED markers missing (csla)");
    assert!(
        base_n > 0,
        "fused SDPA forward never fired on the MHA baseline — the gate is vacuous"
    );
    assert_eq!(
        base_n, csla_n,
        "fused-launch counts diverged between arms (base {base_n} vs csla {csla_n})"
    );
}

/// GPU packed-MHA parity, SELECTIVE policy — the LIVE tape-carry (review
/// F1): --checkpoint-selective SAVES the SDPA outs, so they are adjoint
/// imports, the save phase buffers the aux entries (2 slots, asserted
/// exactly), and the replay re-binds each micro-batch's REAL forward-saved
/// logsumexp into the aux side-band feeding the fused phase-2 backward.
/// This is the configuration the carry machinery exists for.
#[test]
#[ignore = "requires CUDA GPU"]
fn csla_parity_packed_mha_gpu_selective_carry() {
    let (base, csla) = parity_case_with_schedule(
        "csla_layerwise_packed_gqa.nsl",
        true,
        true,
        "packed_mha_sel_gpu",
        &[(
            "GroupedQueryAttention(64, 2, 1, 32, 0.0, 1024, 10000.0, 2)",
            "GroupedQueryAttention(64, 2, 2, 32, 0.0, 1024, 10000.0, 2)",
        )],
        &["--checkpoint-selective"],
        8,
        Some("[csla] layer-major schedule: 3 ranges, 16 layer-grouped params, 2 epilogue params"),
    );
    assert!(
        csla.stderr.contains("[csla] lse tape-carry: 2 slots"),
        "expected the LIVE carry marker (2 buffered LSE slots) under the \
         Selective policy:\n{}",
        csla.stderr
    );
    let base_n = sdpa_fused_count(&base).expect("SDPA_FUSED markers missing (baseline)");
    let csla_n = sdpa_fused_count(&csla).expect("SDPA_FUSED markers missing (csla)");
    assert!(
        base_n > 0,
        "fused SDPA forward never fired on the MHA baseline — the gate is vacuous"
    );
    assert_eq!(
        base_n, csla_n,
        "fused-launch counts diverged between arms (base {base_n} vs csla {csla_n})"
    );
}

/// D2a m/v-streaming parity (GPU): `--optim-state-offload` composes with the
/// layerwise schedule — m/v allocate host-pinned and stage through the
/// wrap_offload envelope AT THE PER-LAYER UPDATE SITES (one layer's staged
/// tensors in flight at a time, drained per group update). Baseline arm =
/// the P3 interleaved offload path; staging is byte-preserving, so parity
/// stays bit-exact.
#[test]
#[ignore = "requires CUDA GPU"]
fn csla_parity_ffn_gpu_mv_streaming() {
    parity_case_with_schedule(
        "csla_layerwise_ffn.nsl",
        true,
        true,
        "ffn_gpu_mv",
        &[],
        &["--optim-state-offload"],
        6,
        Some("[csla] layer-major schedule: 3 ranges, 6 layer-grouped params, 2 epilogue params"),
    );
}

/// D2b whole-loop weight-streaming parity (GPU): layer-grouped params live
/// in pinned host mirrors and hold device buffers only inside their
/// brackets — the forward (sliced per CCR segment) uploads each block
/// before its segment and evicts read-only after its last primal touch;
/// the window backward re-uploads per replay range and writes back after
/// that layer's update; teardown restores for model_save. Streaming is
/// byte-preserving, so the two arms (csla vs csla + --weight-stream) must
/// be BIT-EXACT; anti-vacuity = exact transfer counters (incl. the
/// writeback subset), the placement-pinned schedule line, and the
/// weights-at-peak bracket probe.
#[test]
#[ignore = "requires CUDA GPU"]
fn csla_weight_stream_parity_gpu() {
    let tmp = std::env::temp_dir().join(format!("nsl_csla_ws_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let save_a = tmp.join("csla.nslm");
    let save_b = tmp.join("csla_ws.nslm");

    let base = run_program(
        &program("csla_layerwise_ffn.nsl", true, &save_a, &[]),
        "ws_a",
        true,
        true,
        &["--checkpoint-blocks", "--layerwise-accum"],
    );
    assert!(base.success, "csla arm failed:\n{}", base.stderr);
    let ws = run_program(
        &program("csla_layerwise_ffn.nsl", true, &save_b, &[]),
        "ws_b",
        true,
        true,
        &["--checkpoint-blocks", "--layerwise-accum", "--weight-stream"],
    );
    assert!(ws.success, "--weight-stream arm failed:\n{}", ws.stderr);
    // D1: the streamed forward frees each block's interiors at the block's
    // end too (the bit-exact comparison below then also covers those frees).
    assert_frees_per_segment("ws_a", &base);
    assert_frees_per_segment("ws_b", &ws);

    // Anti-vacuity: the streaming cycle actually ran, with the EXACT part-2
    // transfer arithmetic. 13 micro-batch forwards × 6 streamed params
    // (upload before the layer's segment, read-only evict after its last
    // primal touch) + 6 windows × 6 (range-head upload, post-update
    // writeback evict) = 114 each; the WRITEBACK subset must be exactly
    // 6 windows × 6 = 36 — total counts alone cannot pin it, because a
    // dropped writeback leg is absorbed by the idempotent step-top register
    // belt at identical totals while training on stale mirrors (review
    // D2b-2-5). Register and teardown moves are deliberately uncounted
    // (mirror bootstrap + final restore).
    let (uploads, evicts, writeback) = ws_counts(&ws.stderr);
    assert_eq!(
        (uploads, evicts, writeback),
        (114, 114, 36),
        "weight-stream transfer counts drifted from the designed schedule \
         (13 fwd × 6 + 6 win × 6 = 114 each; 36 writeback)"
    );
    // D2b part 2: the forward really was sliced per CCR segment (prologue +
    // 2 blocks + epilogue) with all 6 layer params on the streaming plan,
    // AND the brackets sit on the right slices — the per-slice vectors pin
    // PLACEMENT (review D2b-2-2: counts + parity are invariant under a
    // widened plan that re-creates full forward residency).
    assert!(
        ws.stderr.contains(
            "[weight-stream] forward streaming: 4 slices, 6 streamed params \
             (6 touched by the primal); uploads/slice [0,3,3,0] \
             evicts/slice [0,3,3,0]"
        ),
        "forward-streaming schedule line missing or changed:\n{}",
        ws.stderr
    );
    // Runtime end-to-end bracket probe: WEIGHTS-surface bytes resident AT
    // the global allocator peak. The baseline holds the FULL model tag-1
    // (`.to(cuda)` brackets the transfer in SURFACE_WEIGHTS): embed 16,384
    // + norms + 2×(norm_f + w_up + w_down) = ~148 KB. Tight streaming
    // brackets keep at most the epilogue residents + ~one block uploaded
    // (~82 KB → ratio ~0.56); a widened EMISSION (all blocks resident
    // through the peak) restores ~1.0. Assert ≤ 0.7 with the same
    // allocator-rounding headroom the m_partial gate uses, plus the
    // baseline ≥ the streamed total as anti-vacuity (the accounting must
    // actually see full residency for the ratio to mean anything).
    let ws_weights_at_peak = marker_i64(&ws.stdout, "WEIGHTS_AT_PEAK")
        .expect("WEIGHTS_AT_PEAK markers missing (ws arm)");
    let base_weights_at_peak = marker_i64(&base.stdout, "WEIGHTS_AT_PEAK")
        .expect("WEIGHTS_AT_PEAK markers missing (baseline arm)");
    assert!(
        base_weights_at_peak >= 131_584,
        "baseline weights-at-peak ({base_weights_at_peak}) below the \
         streamed total — the surface accounting is not seeing residency"
    );
    let ratio = ws_weights_at_peak as f64 / base_weights_at_peak as f64;
    assert!(
        ratio <= 0.7,
        "weights-surface bytes at the global peak did not shrink \
         (ws {ws_weights_at_peak} vs base {base_weights_at_peak}, ratio \
         {ratio:.3}) — forward brackets have widened"
    );
    // Baseline arm must not stream.
    assert!(
        base.stderr
            .lines()
            .find_map(|l| l.strip_prefix("[weight-stream] uploads: "))
            .map(|c| c.starts_with('0'))
            .unwrap_or(true),
        "baseline arm streamed weights:\n{}",
        base.stderr
    );

    // Bit-exact: streaming is byte-preserving end to end (mirror round
    // trips + post-update writebacks + final restore).
    assert_eq!(
        base.loss_stream, ws.loss_stream,
        "loss stream diverged under --weight-stream"
    );
    let bytes_a = std::fs::read(&save_a).expect("csla model_save missing");
    let bytes_b = std::fs::read(&save_b).expect("ws model_save missing");
    assert!(
        bytes_a == bytes_b,
        "saved model bytes diverged under --weight-stream"
    );

    // D1 kill switch under streaming: the streamed forward with the
    // post-forward free list (no stubs, nothing freed between a slice and
    // its evicts) must be byte-identical to the streamed forward that frees
    // per segment, and move the same bytes.
    let save_c = tmp.join("csla_ws_nofree.nslm");
    let nofree = run_program_env(
        &program("csla_layerwise_ffn.nsl", true, &save_c, &[]),
        "ws_c",
        true,
        true,
        &[
            "--checkpoint-blocks",
            "--layerwise-accum",
            "--weight-stream",
        ],
        &[("NSL_CCR_SEGMENT_FREE", "0")],
    );
    assert!(
        nofree.success,
        "--weight-stream kill-switch arm failed:\n{}",
        nofree.stderr
    );
    assert!(
        witness_count(&nofree.stderr).is_none(),
        "NSL_CCR_SEGMENT_FREE=0 still freed per segment under --weight-stream:\n{}",
        nofree.stderr
    );
    assert_eq!(
        ws_counts(&nofree.stderr),
        (114, 114, 36),
        "kill-switch arm transfer counts"
    );
    assert_eq!(
        ws.loss_stream, nofree.loss_stream,
        "the per-segment free changed the loss stream under --weight-stream"
    );
    let bytes_c = std::fs::read(&save_c).expect("ws kill-switch model_save missing");
    assert!(
        bytes_b == bytes_c,
        "the per-segment free changed the saved model under --weight-stream"
    );
}

/// P0.1 weight-streaming PASSTHROUGH-VIEW gate (GPU): the #397 fix extended the
/// view-of-θ residency exclusion from AD-internal struct variants to the
/// user-facing view METHODS (.reshape / .contiguous / .expand / ...), which
/// lower to `PrimalOp::Passthrough`. The fixture buffers the tied LM-head view
/// of `embed` through a reshape -> contiguous -> reshape -> transpose chain, so
/// the primal_view_of walk MUST traverse Passthrough nodes to reach `embed` and
/// keep it resident. If it did not, evicting `embed` would free its storage,
/// the later upload would reallocate elsewhere, and the buffered head view would
/// read recycled memory.
///
/// The gate verifies all three signals the review asked for, not just loss:
///   - MODEL BYTES: bit-exact vs the non-streaming baseline (a recycled-memory
///     read would corrupt the saved model);
///   - POINTER MOVEMENT: the 6 streamed layer params register and reallocate
///     (registered == 6, ptr_moves > 0), while the view-rooted `embed` NEVER
///     registers (so its device pointer never moves);
///   - TRANSFER COUNTERS: the exact designed upload/evict/writeback schedule.
#[test]
#[ignore = "requires CUDA GPU"]
fn csla_weight_stream_passthrough_view_gpu() {
    let tmp = std::env::temp_dir().join(format!("nsl_csla_wsview_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let save_a = tmp.join("view_base.nslm");
    let save_b = tmp.join("view_ws.nslm");

    let base = run_program(
        &program("csla_weight_stream_view_methods.nsl", true, &save_a, &[]),
        "wsview_a",
        true,
        true,
        &["--checkpoint-blocks", "--layerwise-accum"],
    );
    assert!(base.success, "baseline arm failed:\n{}", base.stderr);
    let ws = run_program(
        &program("csla_weight_stream_view_methods.nsl", true, &save_b, &[]),
        "wsview_b",
        true,
        true,
        &["--checkpoint-blocks", "--layerwise-accum", "--weight-stream"],
    );
    assert!(ws.success, "--weight-stream arm failed:\n{}", ws.stderr);

    // The view-of-θ exclusion fired: at least one param (the tied `embed`)
    // stays resident because a buffered Passthrough view aliases its storage.
    assert!(
        ws.stderr.contains("param(s) stay resident"),
        "view-of-θ exclusion line missing — the Passthrough view chain did not \
         keep `embed` resident:\n{}",
        ws.stderr
    );

    // Transfer counters: same designed schedule as the plain FFN fixture
    // (13 fwd × 6 + 6 win × 6 = 114; 36 writeback).
    let (uploads, evicts, writeback) = ws_counts(&ws.stderr);
    assert_eq!(
        (uploads, evicts, writeback),
        (114, 114, 36),
        "weight-stream transfer counts drifted from the designed schedule"
    );

    // Pointer movement: exactly the 6 streamed LAYER params register (their
    // storage is freed on evict), and they reallocate to fresh addresses. The
    // view-rooted `embed` is EXCLUDED, so it never registers — registered
    // counts only the streamed params.
    let (registered, ptr_moves) = ws_ptr_counts(&ws.stderr);
    assert_eq!(
        registered, 6,
        "expected exactly the 6 streamed layer params to register (embed excluded)"
    );
    assert!(
        ptr_moves > 0,
        "streamed params must actually move (evict frees, upload reallocs) — \
         got ptr_moves={ptr_moves}"
    );
    // Baseline must not stream at all.
    let (base_reg, _) = ws_ptr_counts(&base.stderr);
    assert_eq!(base_reg, 0, "baseline arm registered params for streaming");

    // Model bytes: bit-exact end to end. Streaming is byte-preserving ONLY if
    // the buffered head view never read recycled `embed` memory — this is the
    // correctness payoff of keeping `embed` resident through the Passthrough
    // view chain.
    assert_eq!(
        base.loss_stream, ws.loss_stream,
        "loss stream diverged under --weight-stream (recycled-memory read?)"
    );
    let bytes_a = std::fs::read(&save_a).expect("baseline model_save missing");
    let bytes_b = std::fs::read(&save_b).expect("ws model_save missing");
    assert!(
        bytes_a == bytes_b,
        "saved model bytes diverged under --weight-stream — the buffered \
         Passthrough view of `embed` likely read recycled storage (the #397 \
         exclusion regressed)"
    );
}

/// Fused-CE tape-carry parity (GPU): @fused_lm_ce(dtype=f32) composes with
/// the layerwise schedule. Both arms carry the decorator (fused-vs-fused —
/// fused numerics differ from the composite by design), so the diff is the
/// schedule alone and parity is BIT-EXACT. The carry buffers one [B*S] f32
/// logsumexp per micro-batch and re-binds `fused_ce_fwd_lse` by the seeded
/// loss Value per replay; the materialized [B*S, V] logits chain never
/// exists on either arm. Anti-vacuity: exact launch counters (fwd 13 both
/// arms; bwd 13 interleaved vs 12 replayed — the trailing partial window
/// never replays) + the exact carry-slot stderr line; a composite fallback
/// or an inert carry cannot pass.
#[test]
#[ignore = "requires CUDA GPU"]
fn csla_parity_fused_lmce_gpu() {
    let tmp = std::env::temp_dir().join(format!("nsl_csla_fce_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let save_a = tmp.join("fce_base.nslm");
    let save_b = tmp.join("fce_csla.nslm");

    let base = run_program(
        &program("csla_fused_lmce.nsl", true, &save_a, &[]),
        "fce_a",
        true,
        true,
        &["--checkpoint-blocks"],
    );
    assert!(base.success, "fused baseline arm failed:\n{}", base.stderr);
    // Determinism probe: the fused backward scatters dW/dbias via
    // red.global.add.f32 — atomic-order ULP nondeterminism, exactly the
    // embedding-backward situation. Baseline-vs-itself decides whether
    // bit-exact comparison is even available on this kernel/driver combo.
    let save_a2 = tmp.join("fce_base2.nslm");
    let base2 = run_program(
        &program("csla_fused_lmce.nsl", true, &save_a2, &[]),
        "fce_a2",
        true,
        true,
        &["--checkpoint-blocks"],
    );
    assert!(base2.success, "fused baseline rerun failed:\n{}", base2.stderr);
    // Probe on streams AND raw model bytes (review D2c-6): the exact
    // branch compares bytes, so the probe must certify byte-level
    // determinism, not just the printed (rounded) losses.
    let backward_deterministic = base.loss_stream == base2.loss_stream
        && std::fs::read(&save_a).ok() == std::fs::read(&save_a2).ok();
    let csla = run_program(
        &program("csla_fused_lmce.nsl", true, &save_b, &[]),
        "fce_b",
        true,
        true,
        &["--checkpoint-blocks", "--layerwise-accum"],
    );
    assert!(csla.success, "fused csla arm failed:\n{}", csla.stderr);

    // Schedule engaged (not a degenerate all-epilogue shape) + exactly one
    // carried fused-CE LSE slot.
    assert_eq!(
        window_phase_count(&csla.stderr),
        Some(6),
        "csla arm window count:\n{}",
        csla.stderr
    );
    assert_eq!(window_phase_count(&base.stderr), Some(0));
    assert!(
        csla.stderr.contains("[csla] fused-ce tape-carry: 1 slots"),
        "fused-CE carry slot line missing or wrong:\n{}",
        csla.stderr
    );

    // Launch counters: the fused kernel actually ran, the designed number
    // of times, on BOTH arms.
    let fwd_b = marker_i64(&base.stdout, "FUSED_LCE_FWD").expect("base fwd marker");
    let bwd_b = marker_i64(&base.stdout, "FUSED_LCE_BWD").expect("base bwd marker");
    let fwd_c = marker_i64(&csla.stdout, "FUSED_LCE_FWD").expect("csla fwd marker");
    let bwd_c = marker_i64(&csla.stdout, "FUSED_LCE_BWD").expect("csla bwd marker");
    assert_eq!(
        (fwd_b, bwd_b, fwd_c, bwd_c),
        (13, 13, 13, 12),
        "fused-CE launch counts drifted (base fwd/bwd, csla fwd/bwd)"
    );

    // Semantic anchors (targets-dtype + ghost-adjoint lessons): bit-exact
    // parity alone is satisfiable by DETERMINISTIC GARBAGE — the s64-vs-f32
    // targets overread AND the i8-vs-i32 tag-4 misread both produced
    // identical wrong losses on both arms, and the un-drained fused-LCE
    // prune left ghost adjoints that silently dropped every param grad
    // (flat loss, still bit-exact between arms). Two independent anchors:
    //   1. the first loss must sit in the sane CE band for this init —
    //      ln(128)=4.852 plus the logit-variance term (~5.65 measured
    //      against the composite/no-train ground truth);
    //   2. the model must actually TRAIN: last window loss well below the
    //      first (weight-decay-only "training" stays flat).
    let parse = |l: &str| -> Option<f64> {
        l.trim()
            .trim_start_matches("tensor([")
            .trim_end_matches("])")
            .parse()
            .ok()
    };
    let losses: Vec<f64> = base.loss_stream.lines().filter_map(parse).collect();
    let first_loss = *losses.first().expect("empty loss stream");
    // Pinned to the composite-derived ground truth for this deterministic
    // init + data (review D2c-4: a band is not a discriminator — the old
    // (4.5, 6.4) band ADMITTED the tag-4-garbled value 5.19).
    //
    // Re-derived 2026-07-23: the P0 cert campaign fixed `--seed` being a
    // NO-OP for model init, which changed what `--deterministic` initializes
    // and moved this fixture's pre-update loss from 5.6485 to 5.16154. The
    // pin below is today's COMPOSITE (decorator stripped, zero-bias head)
    // first loss — bit-equal to the fused arm's, re-derivable the same way.
    assert!(
        (first_loss - 5.16154).abs() < 0.02,
        "first fused-CE loss {first_loss} != composite ground truth 5.16154 \
         — the kernel is not computing real cross-entropy (targets dtype \
         bridge regressed? if the seeded init changed again, re-derive the \
         pin from the composite twin — see the comment above)"
    );
    // Whole-stream mean separates trained from grads-dropped/frozen
    // (per-block data difficulty makes single-loss descent checks noisy).
    // Re-measured with the seeded init: trained composite mean 4.57;
    // frozen sits near the flat first loss (~5.1+).
    let mean_loss: f64 = losses.iter().sum::<f64>() / losses.len() as f64;
    assert!(
        mean_loss < 4.85,
        "fused-CE mean loss {mean_loss} looks frozen (trained ~4.57, \
         grads-dropped ~5.1+) — ghost-adjoint prune regressed?"
    );

    // Parity: with a deterministic backward, demand bit-exactness (loss
    // stream + model bytes). With the atomic-scatter backward (the current
    // kernel), run-to-run ULP noise makes bit-exactness unavailable even
    // baseline-vs-baseline — fall back to: FIRST loss bit-equal (the
    // pre-update forward has no atomics; a schedule bug that corrupts
    // inputs shows up here exactly) + every later step within a tight
    // relative band (ULP noise compounds to ~1e-6 over 6 steps at lr 2e-3;
    // a wrong replay shows orders of magnitude more).
    if backward_deterministic {
        assert_eq!(
            base.loss_stream, csla.loss_stream,
            "loss stream diverged under --layerwise-accum with @fused_lm_ce"
        );
        let bytes_a = std::fs::read(&save_a).expect("base model_save missing");
        let bytes_b = std::fs::read(&save_b).expect("csla model_save missing");
        assert!(
            bytes_a == bytes_b,
            "saved model bytes diverged under --layerwise-accum with @fused_lm_ce"
        );
    } else {
        let csla_losses: Vec<f64> = csla.loss_stream.lines().filter_map(parse).collect();
        assert_eq!(
            losses.len(),
            csla_losses.len(),
            "loss stream lengths diverged"
        );
        assert_eq!(
            losses.first(),
            csla_losses.first(),
            "FIRST fused-CE loss diverged — the replay's forward inputs or \
             LSE carry are wrong (this is pre-update and atomic-free)"
        );
        for (i, (a, b)) in losses.iter().zip(&csla_losses).enumerate() {
            let rel = (a - b).abs() / a.abs().max(1e-9);
            assert!(
                rel < 1e-4,
                "step {i}: csla loss {b} deviates from baseline {a} \
                 (rel {rel:.2e}) beyond atomic-ULP noise"
            );
        }
    }
}

/// The narrowed refusal: @fused_lm_ce with a non-f32 dtype stays refused
/// under the layerwise schedule (step-scoped cast shadow tensors cannot be
/// carried), with the loud diagnostic — not a silent composite fallback.
#[test]
fn csla_fused_lmce_non_f32_refused() {
    let tmp = std::env::temp_dir().join(format!("nsl_csla_fce_ref_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let save = tmp.join("unused.nslm");
    let out = run_program(
        &program(
            "csla_fused_lmce.nsl",
            false,
            &save,
            &[("dtype=\"f32\"", "dtype=\"f16\"")],
        ),
        "fce_ref",
        false,
        false,
        &["--checkpoint-blocks", "--layerwise-accum"],
    );
    assert!(!out.success, "non-f32 fused-CE under csla must refuse");
    assert!(
        out.stderr
            .contains("supports @fused_lm_ce only with dtype=\"f32\""),
        "wrong refusal:\n{}",
        out.stderr
    );
}

/// Fused-CE × streaming composition (GPU): the exact 1B production stack —
/// @fused_lm_ce + --layerwise-accum + --optim-state-offload +
/// --weight-stream (review D2c-7: previously only the manual 1B run
/// covered it). Streaming and staging are byte-preserving and the forward
/// is deterministic, so the FIRST loss must be bit-equal between the
/// csla arm and the fully-streamed arm; later steps within atomic-ULP
/// noise. Transfer counters and the placement-pinned schedule line carry
/// over from the ws gates (same 2-block structure: 6 streamed params).
#[test]
#[ignore = "requires CUDA GPU"]
fn csla_fused_lmce_streams_gpu() {
    let tmp = std::env::temp_dir().join(format!("nsl_csla_fces_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let save_a = tmp.join("fces_base.nslm");
    let save_b = tmp.join("fces_stream.nslm");

    let base = run_program(
        &program("csla_fused_lmce.nsl", true, &save_a, &[]),
        "fces_a",
        true,
        true,
        &["--checkpoint-blocks", "--layerwise-accum"],
    );
    assert!(base.success, "fused csla arm failed:\n{}", base.stderr);
    let ws = run_program(
        &program("csla_fused_lmce.nsl", true, &save_b, &[]),
        "fces_b",
        true,
        true,
        &[
            "--checkpoint-blocks",
            "--layerwise-accum",
            "--optim-state-offload",
            "--weight-stream",
        ],
    );
    assert!(ws.success, "fused streamed arm failed:\n{}", ws.stderr);

    assert_eq!(window_phase_count(&ws.stderr), Some(6));
    assert!(
        ws.stderr.contains("[csla] fused-ce tape-carry: 1 slots"),
        "carry inert under the streamed composition:\n{}",
        ws.stderr
    );
    assert_eq!(
        ws_counts(&ws.stderr),
        (114, 114, 36),
        "transfer counts drifted under the fused composition"
    );
    assert!(
        ws.stderr.contains(
            "[weight-stream] forward streaming: 4 slices, 6 streamed params \
             (6 touched by the primal); uploads/slice [0,3,3,0] \
             evicts/slice [0,3,3,0]"
        ),
        "forward-streaming schedule line missing under the fused \
         composition:\n{}",
        ws.stderr
    );

    let parse = |l: &str| -> Option<f64> {
        l.trim()
            .trim_start_matches("tensor([")
            .trim_end_matches("])")
            .parse()
            .ok()
    };
    let a: Vec<f64> = base.loss_stream.lines().filter_map(parse).collect();
    let b: Vec<f64> = ws.loss_stream.lines().filter_map(parse).collect();
    assert_eq!(a.len(), b.len(), "loss stream lengths diverged");
    assert_eq!(
        base.loss_stream.lines().next(),
        ws.loss_stream.lines().next(),
        "FIRST loss diverged under byte-preserving streaming — the fused \
         forward read different bytes"
    );
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        let rel = (x - y).abs() / x.abs().max(1e-9);
        assert!(
            rel < 1e-4,
            "step {i}: streamed loss {y} deviates from csla {x} (rel {rel:.2e})"
        );
    }
}

/// D2b × D2a composition (GPU): --weight-stream WITH --optim-state-offload —
/// the exact 1B production configuration (the 9.10 GB measurement). The
/// per-layer update site interleaves the offload envelope's staged-m/v
/// drain with the θ writeback evict; no other gate exercises that
/// interleaving (review D2b-2-4). Both arms carry --optim-state-offload so
/// the diff is the streaming flag alone; bit-exact + exact counters.
#[test]
#[ignore = "requires CUDA GPU"]
fn csla_weight_stream_offload_parity_gpu() {
    let tmp = std::env::temp_dir().join(format!("nsl_csla_wso_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let save_a = tmp.join("csla_off.nslm");
    let save_b = tmp.join("csla_off_ws.nslm");

    let base = run_program(
        &program("csla_layerwise_ffn.nsl", true, &save_a, &[]),
        "wso_a",
        true,
        true,
        &["--checkpoint-blocks", "--layerwise-accum", "--optim-state-offload"],
    );
    assert!(base.success, "csla+offload arm failed:\n{}", base.stderr);
    let ws = run_program(
        &program("csla_layerwise_ffn.nsl", true, &save_b, &[]),
        "wso_b",
        true,
        true,
        &[
            "--checkpoint-blocks",
            "--layerwise-accum",
            "--optim-state-offload",
            "--weight-stream",
        ],
    );
    assert!(ws.success, "csla+offload+ws arm failed:\n{}", ws.stderr);

    assert_eq!(
        ws_counts(&ws.stderr),
        (114, 114, 36),
        "transfer counts drifted under the offload composition"
    );
    assert!(
        ws.stderr.contains(
            "[weight-stream] forward streaming: 4 slices, 6 streamed params \
             (6 touched by the primal); uploads/slice [0,3,3,0] \
             evicts/slice [0,3,3,0]"
        ),
        "forward-streaming schedule line missing under the offload \
         composition:\n{}",
        ws.stderr
    );
    assert_eq!(
        base.loss_stream, ws.loss_stream,
        "loss stream diverged under --weight-stream + --optim-state-offload"
    );
    let bytes_a = std::fs::read(&save_a).expect("csla+offload model_save missing");
    let bytes_b = std::fs::read(&save_b).expect("csla+offload+ws model_save missing");
    assert!(
        bytes_a == bytes_b,
        "saved model bytes diverged under --weight-stream + --optim-state-offload"
    );
}

/// D1b memory-win gate (GPU): the whole point of the layer-major schedule —
/// the m_partial surface peak drops from the full-model window (baseline
/// allocates every accumulator up front) to max(one layer) + the epilogue
/// globals. FFN fixture: full = 37056 elems, layerwise peak = 16448 + 4160 =
/// 20608 elems → ratio 0.556; assert <= 0.7 for allocator-rounding headroom,
/// plus both peaks nonzero (anti-vacuity).
#[test]
#[ignore = "requires CUDA GPU"]
fn csla_mpartial_surface_shrinks_gpu() {
    let tmp = std::env::temp_dir().join(format!("nsl_csla_surface_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();

    let peak_of = |tag: &str, extra: &[&str]| -> f64 {
        let src = program(
            "csla_layerwise_ffn.nsl",
            true,
            &tmp.join(format!("{tag}.nslm")),
            &[],
        );
        let root = repo_root();
        let dir = tmp.join(tag);
        std::fs::create_dir_all(&dir).unwrap();
        let prog = dir.join("surface.nsl");
        std::fs::write(&prog, src).unwrap();
        let out = nested_cargo::command()
            .args(["run", "-q", "--features", "cuda"])
            .arg("--manifest-path")
            .arg(root.join("Cargo.toml"))
            .args(["-p", "nsl-cli", "--features", if cfg!(feature = "cuda") { "cuda" } else { "" }, "--", "run", "--source-ad", "--deterministic"])
            .args(extra)
            .arg(&prog)
            .current_dir(&dir)
            .env("NSL_STDLIB_PATH", root.join("stdlib"))
            .env("NSL_EMBEDDING_BWD_CPU", "1")
            .output()
            .expect("spawn nsl run");
        assert!(
            out.status.success(),
            "{tag} run failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let mut in_peak = false;
        for line in stdout.lines() {
            match line.trim() {
                "MPARTIAL_PEAK_BEGIN" => in_peak = true,
                "MPARTIAL_PEAK_END" => in_peak = false,
                l if in_peak => {
                    let cleaned = l
                        .trim()
                        .trim_start_matches("tensor([")
                        .trim_end_matches("])");
                    if let Ok(v) = cleaned.parse::<f64>() {
                        return v;
                    }
                }
                _ => {}
            }
        }
        panic!("MPARTIAL_PEAK markers missing in {tag} stdout:\n{stdout}");
    };

    let base_peak = peak_of("base", &["--checkpoint-blocks"]);
    let csla_peak = peak_of("csla", &["--checkpoint-blocks", "--layerwise-accum"]);
    assert!(
        base_peak > 0.0 && csla_peak > 0.0,
        "m_partial surface peaks must be nonzero (base {base_peak}, csla {csla_peak})"
    );
    let ratio = csla_peak / base_peak;
    assert!(
        ratio <= 0.7,
        "layerwise m_partial peak did not shrink: csla {csla_peak} / base {base_peak} \
         = {ratio:.3} (expected <= 0.7; schedule projects 0.556 on this fixture)"
    );
    eprintln!(
        "[csla-surface] m_partial peak: baseline {base_peak}B -> layerwise {csla_peak}B \
         (ratio {ratio:.3})"
    );
}

/// Deferral-must-refuse: every unsupported composition dies loudly at
/// compile time instead of silently running the baseline schedule.
#[test]
fn csla_refusals() {
    let tmp = std::env::temp_dir().join(format!("nsl_csla_refusals_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();

    // (a) grad_clip: two-phase clip needs the full-window global norm.
    let clip_src = program(
        "csla_layerwise_ffn.nsl",
        false,
        &tmp.join("clip.nslm"),
        &[(
            "grad_accumulation=2)",
            "grad_accumulation=2, grad_clip=1.0)",
        )],
    );
    let clip = run_program(
        &clip_src,
        "refuse_clip",
        false,
        false,
        &["--checkpoint-blocks", "--layerwise-accum"],
    );
    assert!(!clip.success, "grad_clip + --layerwise-accum must refuse");
    assert!(
        clip.stderr.contains("incompatible with grad_clip"),
        "expected the grad_clip refusal, got:\n{}",
        clip.stderr
    );

    // (b) missing --checkpoint-blocks: clap-level `requires` error.
    let plain_src = program("csla_layerwise_ffn.nsl", false, &tmp.join("noccr.nslm"), &[]);
    let noccr = run_program(&plain_src, "refuse_noccr", false, false, &["--layerwise-accum"]);
    assert!(
        !noccr.success,
        "--layerwise-accum without --checkpoint-blocks must refuse"
    );
    assert!(
        noccr.stderr.contains("checkpoint-blocks") || noccr.stderr.contains("checkpoint_blocks"),
        "expected the clap requires error naming checkpoint-blocks, got:\n{}",
        noccr.stderr
    );

    // (c) missing --source-ad: codegen admission error. Bypass the shared
    // runner (it always passes --source-ad) with a direct invocation.
    let root = repo_root();
    let prog = tmp.join("no_source_ad.nsl");
    std::fs::write(
        &prog,
        program("csla_layerwise_ffn.nsl", false, &tmp.join("nosad.nslm"), &[]),
    )
    .unwrap();
    let out = nested_cargo::command()
        .arg("run")
        .arg("-q")
        .arg("--manifest-path")
        .arg(root.join("Cargo.toml"))
        .args([
            "-p",
            "nsl-cli",
            "--",
            "run",
            "--checkpoint-blocks",
            "--layerwise-accum",
        ])
        .arg(&prog)
        .current_dir(&tmp)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl run");
    assert!(
        !out.status.success(),
        "--layerwise-accum without --source-ad must refuse"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("requires --source-ad"),
        "expected the source-ad refusal, got:\n{stderr}"
    );
}

/// Parse the `[grad-integrity]` atexit block:
/// `(checks, expected, gradient, finite, nonzero, missing_is_empty)`.
fn grad_integrity_report(stderr: &str) -> Option<(i64, i64, i64, i64, i64, bool)> {
    // Scope the parse to the lines following the [grad-integrity] header so
    // a future subsystem printing a colliding key can't satisfy a field.
    let block: Vec<&str> = stderr
        .lines()
        .skip_while(|l| l.trim() != "[grad-integrity]")
        .skip(1)
        .take(6)
        .collect();
    let field = |key: &str| -> Option<i64> {
        block
            .iter()
            .find_map(|l| l.trim().strip_prefix(key))
            .and_then(|v| v.trim().parse::<i64>().ok())
    };
    let missing_empty = block
        .iter()
        .find_map(|l| l.trim().strip_prefix("missing=["))
        .map(|rest| rest.trim_end_matches(']').trim().is_empty())?;
    Some((
        field("checks=")?,
        field("expected_params=")?,
        field("gradient_params=")?,
        field("finite=")?,
        field("nonzero=")?,
        missing_empty,
    ))
}

/// The per-parameter contribution-count fields, APPENDED after the six-line
/// prefix above: `(notes_expected, notes_observed, under_noted, over_noted)`.
///
/// These are what make a param that received k of the window's N micro-batch
/// gradients visible at all: the window bracket merges repeat notes, so
/// present/finite/nonzero cannot tell k<N from N, while `fase_emit_accumulate`
/// scales by 1/N per note — so such a param trains on k/N of its gradient,
/// silently. Parsed by LABEL inside a generous bounded window (the report is
/// 11 lines today; 32 leaves slack), never by line position.
fn grad_integrity_notes(stderr: &str) -> Option<(i64, String, Vec<i64>, Vec<i64>)> {
    let block: Vec<&str> = stderr
        .lines()
        .skip_while(|l| l.trim() != "[grad-integrity]")
        .skip(1)
        .take(32)
        .collect();
    let idx_list = |key: &str| -> Option<Vec<i64>> {
        let rest = block
            .iter()
            .find_map(|l| l.trim().strip_prefix(key))?
            .trim()
            .trim_start_matches('[')
            .trim_end_matches(']');
        if rest.trim().is_empty() {
            return Some(Vec::new());
        }
        rest.split(',').map(|s| s.trim().parse().ok()).collect()
    };
    Some((
        block
            .iter()
            .find_map(|l| l.trim().strip_prefix("notes_expected="))?
            .trim()
            .parse()
            .ok()?,
        block
            .iter()
            .find_map(|l| l.trim().strip_prefix("notes_observed="))?
            .trim()
            .to_string(),
        idx_list("under_noted=")?,
        idx_list("over_noted=")?,
    ))
}

/// P0.3 wiring gate: `--grad-integrity` must feed from the CSLA windowed
/// replay. Before the wiring it reported checks=0 there (with a loud
/// warning); a gate reading that report would have passed vacuously.
///
///   - checks == the complete-window count (6): the bracket is
///     window-scoped — one integrity step per optimizer step — and the
///     trailing partial window must NOT check, exactly as it must not step;
///   - full coverage on the WORST step: every trainable param (6 layer-
///     grouped + 2 epilogue) present, finite, nonzero; missing=[];
///   - anti-vacuity: the CSLA window backward itself fired 6 times, so the
///     report cannot have come from the baseline path (and the old warning
///     text must be gone);
///   - observe-only: the loss stream is bit-identical to the un-flagged
///     layerwise arm (probed for env determinism first, gate discipline).
#[test]
fn csla_grad_integrity_layerwise_cpu() {
    let tmp = std::env::temp_dir().join(format!("nsl_csla_gi_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let save_a = tmp.join("gi_plain_a.nslm");
    let save_b = tmp.join("gi_plain_b.nslm");
    let save_f = tmp.join("gi_flagged.nslm");

    // Env-determinism probe: two identical un-flagged layerwise runs.
    let plain_a = run_program(
        &program("csla_layerwise_ffn.nsl", false, &save_a, &[]),
        "gi_plain_a",
        false,
        false,
        &["--checkpoint-blocks", "--layerwise-accum"],
    );
    assert!(plain_a.success, "plain layerwise run A failed:\n{}", plain_a.stderr);
    let plain_b = run_program(
        &program("csla_layerwise_ffn.nsl", false, &save_b, &[]),
        "gi_plain_b",
        false,
        false,
        &["--checkpoint-blocks", "--layerwise-accum"],
    );
    assert!(plain_b.success, "plain layerwise run B failed:\n{}", plain_b.stderr);
    let env_deterministic = plain_a.loss_stream == plain_b.loss_stream;

    // Flagged arm.
    let flagged = run_program(
        &program("csla_layerwise_ffn.nsl", false, &save_f, &[]),
        "gi_flagged",
        false,
        false,
        &["--checkpoint-blocks", "--layerwise-accum", "--grad-integrity"],
    );
    assert!(flagged.success, "--grad-integrity layerwise run failed:\n{}", flagged.stderr);

    // Anti-vacuity: the windowed replay actually ran, and the pre-wiring
    // "not wired" warning is gone.
    assert_eq!(
        window_phase_count(&flagged.stderr),
        Some(6),
        "csla window backward did not fire 6 times:\n{}",
        flagged.stderr
    );
    assert!(
        !flagged.stderr.contains("is not wired into"),
        "stale not-wired warning still printed:\n{}",
        flagged.stderr
    );

    let (checks, expected, gradient, finite, nonzero, missing_empty) =
        grad_integrity_report(&flagged.stderr)
            .unwrap_or_else(|| panic!("no [grad-integrity] report in:\n{}", flagged.stderr));
    assert_eq!(
        checks, 6,
        "grad-integrity checks != window count (window-scoped bracket):\n{}",
        flagged.stderr
    );
    assert_eq!(expected, 8, "ffn fixture has 6 layer-grouped + 2 epilogue params");
    assert_eq!(gradient, expected, "some param received no gradient on some window");
    assert_eq!(finite, expected, "some param gradient had NaN/Inf on some window");
    assert_eq!(nonzero, expected, "some param gradient was all-zero on some window");
    assert!(missing_empty, "missing list not empty:\n{}", flagged.stderr);

    // Per-micro-batch resolution INSIDE the window bracket. The fixture runs
    // grad_accumulation=2, and every param's adjoint op lives in exactly one
    // replay range, so each param must be consumed exactly twice per window.
    // notes_expected==2 is the anti-vacuity witness that the emitter's
    // declaration actually reached the runtime (0 would mean undeclared, and
    // the two verdict lines would then be empty for free).
    let (n_exp, n_obs, under, over) = grad_integrity_notes(&flagged.stderr)
        .unwrap_or_else(|| panic!("no contribution-count fields in:\n{}", flagged.stderr));
    assert_eq!(n_exp, 2, "the window must declare grad_accumulation notes/param");
    assert_eq!(n_obs, "2..2", "every param got exactly both micro-batches");
    assert!(
        under.is_empty() && over.is_empty(),
        "clean run must have no count deviation: under={under:?} over={over:?}"
    );

    // Observe-only: the diagnostic must not perturb training. Byte-compare
    // the saved models too — a perturbation in the FINAL window's update is
    // invisible to the printed losses.
    if env_deterministic {
        assert_eq!(
            plain_a.loss_stream, flagged.loss_stream,
            "--grad-integrity changed the CSLA loss stream (must observe only)"
        );
        let bytes_plain = std::fs::read(&save_a).expect("plain model_save missing");
        let bytes_flagged = std::fs::read(&save_f).expect("flagged model_save missing");
        assert!(
            bytes_plain == bytes_flagged,
            "--grad-integrity changed the saved model bytes (must observe only)"
        );
    } else {
        let first_p = plain_a.loss_stream.lines().next().unwrap_or("");
        let first_f = flagged.loss_stream.lines().next().unwrap_or("");
        assert_eq!(first_p, first_f, "first loss must match even in nondeterministic envs");
    }
}

/// Anti-vacuity for the CSLA contribution counter — the item's dominant risk.
///
/// One-note-per-(param, micro-batch) is STRUCTURALLY true today:
/// `partition_ranges` is a proven partition (its own unit test asserts no gap
/// or overlap) and a Wengert result VarId has exactly one producing op, so the
/// FASE hook fires once per param per replay. `under_noted`/`over_noted`
/// therefore read `[]` on every fixture in the tree, and a stub printing a
/// constant `[]` would be indistinguishable from the real check. The announced
/// `NSL_GRAD_INTEGRITY_FAULT` hook is what makes the failing arm reachable.
///
/// The load-bearing assertion is that in the `drop` arm ALL SIX pre-existing
/// report fields still read fully green while param 0 received one of the
/// window's two micro-batch gradients. `fase_emit_accumulate` applies the 1/N
/// scale PER NOTE, so that param trains on half its gradient, biased toward
/// the micro-batch that did contribute — the #396-class silent loss this gate
/// exists to convert into a signal, and invisible here before the count.
#[test]
fn csla_grad_integrity_detects_partial_and_double_contributions() {
    let tmp = std::env::temp_dir().join(format!("nsl_csla_gi_fault_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let args = ["--checkpoint-blocks", "--layerwise-accum", "--grad-integrity"];

    // (a) drop: param 0 loses its FIRST contribution in every window (1 of 2).
    let dropped = run_program_env(
        &program("csla_layerwise_ffn.nsl", false, &tmp.join("gi_drop.nslm"), &[]),
        "gi_fault_drop",
        false,
        false,
        &args,
        &[("NSL_GRAD_INTEGRITY_FAULT", "drop:0")],
    );
    assert!(dropped.success, "drop-fault run failed:\n{}", dropped.stderr);
    assert!(
        dropped.stderr.contains("FAULT INJECTION ACTIVE"),
        "the fault hook must announce itself — an unannounced one would let a \
         faulted run be mistaken for a real certification:\n{}",
        dropped.stderr
    );
    let (checks, expected, gradient, finite, nonzero, missing_empty) =
        grad_integrity_report(&dropped.stderr)
            .unwrap_or_else(|| panic!("no [grad-integrity] report in:\n{}", dropped.stderr));
    assert_eq!(
        (checks, expected, gradient, finite, nonzero, missing_empty),
        (6, 8, 8, 8, 8, true),
        "the six legacy fields must be BLIND to a k-of-N gradient loss — if \
         this ever fails they grew a signal and the rationale above is stale:\n{}",
        dropped.stderr
    );
    let (n_exp, n_obs, under, over) = grad_integrity_notes(&dropped.stderr)
        .unwrap_or_else(|| panic!("no contribution-count fields in:\n{}", dropped.stderr));
    assert_eq!(n_exp, 2);
    assert_eq!(under, vec![0], "param 0 got 1 of 2 micro-batch gradients");
    assert!(over.is_empty(), "a dropped note is not an over-note: {over:?}");
    assert_eq!(n_obs, "1..2", "the surviving params still got both");

    // (b) double: param 3's gradient is consumed twice per micro-batch, so it
    // double-counts into m_partial at the same 1/N scale.
    let doubled = run_program_env(
        &program("csla_layerwise_ffn.nsl", false, &tmp.join("gi_dbl.nslm"), &[]),
        "gi_fault_double",
        false,
        false,
        &args,
        &[("NSL_GRAD_INTEGRITY_FAULT", "double:3")],
    );
    assert!(doubled.success, "double-fault run failed:\n{}", doubled.stderr);
    let (_, d_obs, d_under, d_over) = grad_integrity_notes(&doubled.stderr)
        .unwrap_or_else(|| panic!("no contribution-count fields in:\n{}", doubled.stderr));
    assert_eq!(d_over, vec![3], "param 3 was consumed 4 times, not 2");
    assert!(d_under.is_empty(), "a doubled note is not an under-note: {d_under:?}");
    assert_eq!(d_obs, "2..4");

    // (c) control: same program, same args, no fault. Proves the verdict is
    // not simply stuck on (and that the two arms above differ because of the
    // injected fault, not because of the flag combination).
    let clean = run_program_env(
        &program("csla_layerwise_ffn.nsl", false, &tmp.join("gi_ctl.nslm"), &[]),
        "gi_fault_control",
        false,
        false,
        &args,
        &[],
    );
    assert!(clean.success, "control run failed:\n{}", clean.stderr);
    assert!(
        !clean.stderr.contains("FAULT INJECTION ACTIVE"),
        "the control run must not have the fault hook armed:\n{}",
        clean.stderr
    );
    let (c_exp, c_obs, c_under, c_over) = grad_integrity_notes(&clean.stderr)
        .unwrap_or_else(|| panic!("no contribution-count fields in:\n{}", clean.stderr));
    assert_eq!(c_exp, 2);
    assert_eq!(c_obs, "2..2");
    assert!(
        c_under.is_empty() && c_over.is_empty(),
        "control run must be clean: under={c_under:?} over={c_over:?}"
    );
}

/// Parse the `[weight-stream] residency:` posture line.
/// Returns `(pinned, registered, pinned_bytes, streamed_bytes)` — EXACT
/// bytes, because these fixtures' whole parameter set is a few hundred KiB
/// and the MiB rendering rounds it away.
fn residency_counts(stderr: &str) -> (i64, i64, u64, u64) {
    let line = stderr
        .lines()
        .find(|l| l.contains("[weight-stream] residency:"))
        .unwrap_or_else(|| panic!("no residency line:\n{stderr}"));
    let field = |label: &str| -> String {
        line.split(&format!("{label}="))
            .nth(1)
            .unwrap_or_else(|| panic!("no {label} in:\n{line}"))
            .split_whitespace()
            .next()
            .unwrap()
            .to_string()
    };
    let pinned: i64 = field("pinned").parse().unwrap();
    // "pinned=N of M param(s)" — M is the token after "of".
    let registered: i64 = line
        .split(" of ")
        .nth(1)
        .and_then(|r| r.split_whitespace().next())
        .and_then(|t| t.parse().ok())
        .unwrap_or_else(|| panic!("no registered count in:\n{line}"));
    (
        pinned,
        registered,
        field("pinned_bytes").parse().unwrap(),
        field("streamed_bytes").parse().unwrap(),
    )
}

/// The capacity-aware residency policy: on a card with headroom,
/// `--weight-stream` keeps parameters DEVICE-RESIDENT and moves zero
/// parameter bytes over PCIe — while producing a BIT-IDENTICAL loss stream
/// and checkpoint to the streaming path.
///
/// Why this matters beyond the gate: the measured 1B@2048 configuration was
/// paying ~3.7 GiB of H2D per step to stream a parameter set that fits in
/// VRAM with ~18 GiB to spare, because streaming was an unconditional
/// consequence of the flag rather than a decision. Dropping that traffic is
/// worth ~16% of step time at 1B (914.6 -> 770.8 ms/step measured).
///
/// Both arms run the SAME binary with the SAME flags — only
/// `NSL_WS_RESIDENT` differs — so any loss divergence is attributable to the
/// residency decision alone and nothing else.
#[test]
#[ignore = "requires CUDA GPU"]
fn weight_stream_residency_is_bit_exact_and_moves_no_bytes_gpu() {
    let tmp = std::env::temp_dir().join(format!("nsl_ws_resident_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let save_stream = tmp.join("stream.nslm");
    let save_resident = tmp.join("resident.nslm");
    let flags = ["--checkpoint-blocks", "--layerwise-accum", "--weight-stream"];

    // Arm A: policy OFF — the pre-existing unconditional streaming stack.
    let streamed = run_program_env(
        &program("csla_layerwise_ffn.nsl", true, &save_stream, &[]),
        "res_stream",
        true,
        true,
        &flags,
        &[("NSL_WS_RESIDENT", "0")],
    );
    assert!(streamed.success, "streaming arm failed:\n{}", streamed.stderr);

    // Arm B: policy ON (the default) — same flags, same binary.
    let resident = run_program_env(
        &program("csla_layerwise_ffn.nsl", true, &save_resident, &[]),
        "res_pinned",
        true,
        true,
        &flags,
        &[("NSL_WS_RESIDENT", "1")],
    );
    assert!(resident.success, "resident arm failed:\n{}", resident.stderr);

    // 1. Bit-exactness. A host round trip is an exact copy, so residency can
    //    only change WHERE the bytes live, never their value.
    assert_eq!(
        streamed.loss_stream, resident.loss_stream,
        "residency changed the loss stream — it must be a pure placement \
         decision\nstreamed stderr:\n{}\nresident stderr:\n{}",
        streamed.stderr, resident.stderr
    );
    let a = std::fs::read(&save_stream).expect("streaming .nslm");
    let b = std::fs::read(&save_resident).expect("resident .nslm");
    assert_eq!(a, b, "residency changed the saved model bytes");

    // 2. The policy actually engaged, and engaged COMPLETELY: this fixture is
    //    a few MiB against a multi-GiB card, so every registered param must
    //    pin and nothing may stream.
    let (pinned, registered, pinned_bytes, streamed_bytes) =
        residency_counts(&resident.stderr);
    assert!(registered > 0, "no params registered — gate is vacuous");
    assert_eq!(
        pinned, registered,
        "expected every param resident on a card with this much headroom:\n{}",
        resident.stderr
    );
    assert!(
        pinned_bytes > 0,
        "pinned zero bytes:\n{}",
        resident.stderr
    );
    assert_eq!(
        streamed_bytes, 0,
        "streamed bytes on a fully-resident run:\n{}",
        resident.stderr
    );
    // The streaming control must account for the same parameter set on the
    // other side of the decision — otherwise "pinned_bytes > 0" could be a
    // single tiny param while the rest went missing.
    let (_, _, ctl_pinned_bytes, ctl_streamed_bytes) = residency_counts(&streamed.stderr);
    assert_eq!(ctl_pinned_bytes, 0, "control arm pinned despite NSL_WS_RESIDENT=0");
    assert_eq!(
        ctl_streamed_bytes, pinned_bytes,
        "the two arms disagree about the total parameter bytes under \
         management — one of them is losing params"
    );

    // 3. Zero parameter traffic — the whole point. The streaming arm is the
    //    non-vacuity witness: it must move a nonzero, much larger amount, or
    //    "0 uploads" would prove nothing about the policy.
    let (up_res, ev_res, wb_res) = ws_counts(&resident.stderr);
    assert_eq!(
        (up_res, ev_res, wb_res),
        (0, 0, 0),
        "a fully-resident run must not upload, evict or write back:\n{}",
        resident.stderr
    );
    let (up_str, ..) = ws_counts(&streamed.stderr);
    assert!(
        up_str > 0,
        "control arm did not stream, so the 0-upload assertion above is \
         vacuous:\n{}",
        streamed.stderr
    );

    // 4. Pointer stability is a free consequence worth pinning: a pinned
    //    param never has its storage freed and reallocated, so the moves
    //    counter — which the #397 view-of-theta hazard is about — stays 0.
    assert!(
        resident
            .stderr
            .lines()
            .any(|l| l.contains("[weight-stream] uploads:") && l.contains("ptr_moves: 0")),
        "resident params must never move:\n{}",
        resident.stderr
    );

    // 5. The posture line's audit tail must be POPULATED. It is printed at
    //    atexit, which runs after teardown clears the plan, so without a
    //    snapshot every one of these fields is silently blank — and they are
    //    the only way to see WHY the policy decided what it did.
    for field in ["free_at_decision=", "total=", "reserve=", "must_free="] {
        assert!(
            resident.stderr.contains(field),
            "residency posture is missing {field} — the atexit report read a \
             plan that teardown had already cleared:\n{}",
            resident.stderr
        );
    }
}

/// Residency × the ARENA PACK paths (`--stream-arena --stream-prefetch
/// --stream-async-writeback`).
///
/// This arm exists because the pack paths make assumptions a pinned
/// parameter violates by construction — `arena_slot == -1` while
/// `data != null`, which three separate sites treat as a fatal
/// pack-grouping mismatch — and because a pack that is entirely pinned
/// acquires no slot at all, while codegen still emits the `await`. Without
/// this arm the residency policy has ZERO coverage of the pack paths, and
/// the gates that do cover them pin the policy off.
///
/// It also guards a refcount invariant that no assertion can see directly:
/// `upload_pack` must charge the slot only for members it actually staged,
/// or a partially-pinned pack strands one device + pinned-host buffer per
/// upload. That leak shows up here as a run that OOMs or balloons rather
/// than a failed assert, which is why the arm runs long enough to repeat.
#[test]
#[ignore = "requires CUDA GPU"]
fn weight_stream_residency_composes_with_arena_pack_paths_gpu() {
    let tmp = std::env::temp_dir().join(format!("nsl_ws_res_pack_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let save_stream = tmp.join("pack_stream.nslm");
    let save_resident = tmp.join("pack_resident.nslm");
    let flags = [
        "--checkpoint-blocks",
        "--layerwise-accum",
        "--weight-stream",
        "--stream-arena",
        "--stream-prefetch",
        "--stream-async-writeback",
    ];

    let streamed = run_program_env(
        &program("csla_layerwise_ffn.nsl", true, &save_stream, &[]),
        "pack_stream",
        true,
        true,
        &flags,
        &[("NSL_WS_RESIDENT", "0")],
    );
    assert!(
        streamed.success,
        "arena/prefetch/async streaming arm failed:\n{}",
        streamed.stderr
    );

    let resident = run_program_env(
        &program("csla_layerwise_ffn.nsl", true, &save_resident, &[]),
        "pack_resident",
        true,
        true,
        &flags,
        &[("NSL_WS_RESIDENT", "1")],
    );
    assert!(
        resident.success,
        "arena/prefetch/async resident arm failed — a pinned param reached a \
         pack path that aborts on it:\n{}",
        resident.stderr
    );

    assert_eq!(
        streamed.loss_stream, resident.loss_stream,
        "residency changed the loss stream under the pack paths\nstreamed:\n{}\nresident:\n{}",
        streamed.stderr, resident.stderr
    );
    let a = std::fs::read(&save_stream).expect("streaming .nslm");
    let b = std::fs::read(&save_resident).expect("resident .nslm");
    assert_eq!(a, b, "residency changed saved bytes under the pack paths");

    let (pinned, registered, ..) = residency_counts(&resident.stderr);
    assert!(registered > 0, "no params registered — gate is vacuous");
    assert_eq!(
        pinned, registered,
        "expected every param resident on a card with this headroom:\n{}",
        resident.stderr
    );
    // The streaming control must genuinely have exercised the PACK path, or
    // "resident survives the pack paths" is proven against nothing.
    assert!(
        streamed
            .stderr
            .lines()
            .any(|l| l.contains("[weight-stream] uploads:") && !l.contains("pack_uploads: 0")),
        "control arm never used the arena pack path, so this gate proves \
         nothing about residency x packs:\n{}",
        streamed.stderr
    );
}
