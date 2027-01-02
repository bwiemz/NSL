//! The attention builtins release each tensor of their op chain after its last
//! use.
//!
//! Held until the tape stopped, every training layer kept four
//! batch x heads x S x S tensors through the backward, where the softmax output
//! is the only one the backward reads. Without a tape all four lived until the
//! chain ended.
//!
//! The memory tests run a built program under an address-space limit that it
//! can only meet when the tensors are released. The gradient tests compare each
//! builtin with the same maths written out, with freed memory overwritten, so a
//! release that came too early shows as a difference.

use std::path::Path;
use std::process::{Command, Output};

fn stdlib() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib")
}

fn nsl(dir: &Path, source: &str, args: &[&str]) -> Output {
    let program = dir.join("program.nsl");
    std::fs::write(&program, source).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .arg(&program)
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", stdlib())
        // Freed blocks are overwritten (glibc).
        .env("MALLOC_PERTURB_", "165")
        .output()
        .unwrap()
}

fn stdout_of(source: &str) -> String {
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), source, &["run"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

/// Build `source` and run it with `limit_kb` of address space. One thread and
/// one allocator arena keep the baseline far below that on any machine.
#[cfg(target_os = "linux")]
fn runs_within(limit_kb: u32, source: &str) {
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("prog");
    let out = nsl(dir.path(), source, &["build", "-o", program.to_str().unwrap()]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let out = Command::new("sh")
        .arg("-c")
        .arg(format!("ulimit -v {limit_kb}; exec ./prog"))
        .current_dir(dir.path())
        .env("MALLOC_ARENA_MAX", "1")
        .env("NSL_CPU_THREADS", "1")
        .output()
        .unwrap();
    assert!(
        out.status.success() && out.stdout.ends_with(b"done\n"),
        "{:?}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Four layers of 16 MB score matrices, two causal and two not. Their softmax
/// outputs are 64 MB; with the other intermediates kept too the program needs
/// about 290 MB, without them about 125 MB.
#[test]
#[cfg(target_os = "linux")]
fn training_keeps_one_score_tensor_per_layer() {
    runs_within(
        200_000,
        r#"let x = ones([1, 4, 1024, 1])
model M:
    w: Tensor = ones([1]) * 0.5
    fn forward(self, x: Tensor) -> Tensor:
        let q = x * self.w
        let a = scaled_dot_product_attention(q, q, q, 1.0, true)
        let b = scaled_dot_product_attention(q, q, a, 1.0, true)
        let c = scaled_dot_product_attention(q, q, b, 1.0, false)
        return scaled_dot_product_attention(q, q, c, 1.0, false)
let m = M()
train(model = m, epochs = 2):
    optimizer: SGD(lr = 0.0001)
    step(batch):
        let loss = mean(m.forward(x))
print("done")
"#,
    );
}

/// The same for the additive-mask builtins.
#[test]
#[cfg(target_os = "linux")]
fn masked_and_packed_training_keep_one_score_tensor_per_layer() {
    runs_within(
        200_000,
        r#"let x = ones([1, 4, 1024, 1])
let mask = zeros([1, 1, 1024, 1024])
let segments = ones([1, 1024])
model M:
    w: Tensor = ones([1]) * 0.5
    fn forward(self, x: Tensor, mask: Tensor, segments: Tensor) -> Tensor:
        let q = x * self.w
        let a = scaled_dot_product_attention_masked(q, q, q, 1.0, mask)
        let b = scaled_dot_product_attention_masked(q, q, a, 1.0, mask)
        let c = scaled_dot_product_attention_packed(q, q, b, 1.0, segments)
        return scaled_dot_product_attention_packed(q, q, c, 1.0, segments)
let m = M()
train(model = m, epochs = 2):
    optimizer: SGD(lr = 0.0001)
    step(batch):
        let loss = mean(m.forward(x, mask, segments))
print("done")
"#,
    );
}

/// Grouped K/V, expanded to Q's head count for the chain: the expanded copies
/// go too.
#[test]
#[cfg(target_os = "linux")]
fn grouped_kv_training_keeps_one_score_tensor_per_layer() {
    runs_within(
        200_000,
        r#"let q = ones([1, 4, 1024, 1])
let k = ones([1, 2, 1024, 1])
model M:
    w: Tensor = ones([1]) * 0.5
    fn forward(self, q: Tensor, k: Tensor) -> Tensor:
        let h = q * self.w
        let kk = k * self.w
        let a = scaled_dot_product_attention(h, kk, kk, 1.0, true)
        let b = scaled_dot_product_attention(a, kk, kk, 1.0, true)
        let c = scaled_dot_product_attention(b, kk, kk, 1.0, true)
        return scaled_dot_product_attention(c, kk, kk, 1.0, true)
let m = M()
train(model = m, epochs = 2):
    optimizer: SGD(lr = 0.0001)
    step(batch):
        let loss = mean(m.forward(q, k))
print("done")
"#,
    );
}

/// Without a tape: one layer of 64 MB score matrices. Two are alive at a time
/// (about 170 MB in all); four needed about 300 MB.
#[test]
#[cfg(target_os = "linux")]
fn inference_releases_scores_before_the_softmax_output_is_used() {
    runs_within(
        230_000,
        r#"let x = ones([1, 4, 2048, 1])
for i in range(3):
    let y = scaled_dot_product_attention(x, x, x, 1.0, true)
    print(y.sum())
print("done")
"#,
    );
}

/// Trains two attention layers built from `body` for three steps and prints the
/// losses and the weights. K and V have `kv_heads` heads, Q has four.
fn training_program(kv_heads: u32, mask: &str, body: &[&str]) -> String {
    let body: String = body.iter().map(|line| format!("        {line}\n")).collect();
    let width = kv_heads * 2;
    format!(
        r#"manual_seed(3)
model Attn:
    wq: Tensor = randn([8, 8]) * 0.3
    wk: Tensor = randn([8, {width}]) * 0.3
    wv: Tensor = randn([8, {width}]) * 0.3
    fn forward(self, x: Tensor, mask: Tensor) -> Tensor:
        let q = (x @ self.wq).reshape([2, 6, 4, 2]).transpose(1, 2)
        let k = (x @ self.wk).reshape([2, 6, {kv_heads}, 2]).transpose(1, 2)
        let v = (x @ self.wv).reshape([2, 6, {kv_heads}, 2]).transpose(1, 2)
{body}
let m = Attn()
let x = randn([2, 6, 8])
let r = randn([2, 4, 6, 2])
let mask = {mask}

train(model = m, epochs = 3):
    optimizer: SGD(lr = 0.5)
    step(batch):
        let loss = sum(m.forward(x, mask) * r)
    callbacks:
        on_step(step, loss):
            print(loss)
print(m.wq)
print(m.wk)
print(m.wv)
"#
    )
}

/// `softmax((q @ k^T) * 0.7 [+ mask]) @ v`, as one expression.
fn written_out(k: &str, v: &str, mask: Option<&str>) -> String {
    let mask = mask.map(|m| format!(" + {m}")).unwrap_or_default();
    format!("softmax((q @ {k}.transpose(-2, -1)) * 0.7{mask}, -1) @ {v}")
}

#[track_caller]
fn same_training(builtin: String, by_hand: String) {
    let (builtin, by_hand) = (stdout_of(&builtin), stdout_of(&by_hand));
    assert!(builtin.lines().count() >= 6, "{builtin}");
    assert_eq!(builtin, by_hand);
}

#[test]
fn causal_and_full_gradients_match_the_written_out_attention() {
    for (flag, mask) in [("true", Some("causal_mask(6)")), ("false", None)] {
        same_training(
            training_program(
                4,
                "zeros([1])",
                &[
                    &format!("let a = scaled_dot_product_attention(q, k, v, 0.7, {flag})"),
                    &format!("return scaled_dot_product_attention(q, k, a, 0.7, {flag})"),
                ],
            ),
            training_program(
                4,
                "zeros([1])",
                &[
                    &format!("let a = {}", written_out("k", "v", mask)),
                    &format!("return {}", written_out("k", "a", mask)),
                ],
            ),
        );
    }
}

#[test]
fn grouped_kv_gradients_match_the_written_out_attention() {
    let expand = |t: &str| {
        format!(
            "let {t}e = {t}.reshape([2, 2, 1, 6, 2]).expand([2, 2, 2, 6, 2])\
             .contiguous().reshape([2, 4, 6, 2])"
        )
    };
    for (flag, mask) in [("true", Some("causal_mask(6)")), ("false", None)] {
        same_training(
            training_program(
                2,
                "zeros([1])",
                &[&format!("return scaled_dot_product_attention(q, k, v, 0.7, {flag})")],
            ),
            training_program(
                2,
                "zeros([1])",
                &[&expand("k"), &expand("v"), &format!("return {}", written_out("ke", "ve", mask))],
            ),
        );
    }
}

#[test]
fn masked_gradients_match_the_written_out_attention() {
    let mask = "randn([1, 1, 6, 6])";
    same_training(
        training_program(
            4,
            mask,
            &[
                "let a = scaled_dot_product_attention_masked(q, k, v, 0.7, mask)",
                "return scaled_dot_product_attention_masked(q, k, a, 0.7, mask)",
            ],
        ),
        training_program(
            4,
            mask,
            &[
                &format!("let a = {}", written_out("k", "v", Some("mask"))),
                &format!("return {}", written_out("k", "a", Some("mask"))),
            ],
        ),
    );
}

/// The packed builtin derives its mask from the segment ids: 0 where the key is
/// in the query's segment and not after it, -1e9 elsewhere.
#[test]
fn packed_gradients_match_the_written_out_attention() {
    let segments = [[1, 1, 1, 2, 2, 2], [1, 1, 2, 2, 3, 3]];
    let rows = segments.map(|seg| {
        let rows: Vec<String> = (0..6)
            .map(|i| {
                let row: Vec<&str> = (0..6)
                    .map(|j| if seg[i] == seg[j] && j <= i { "0.0" } else { "-1000000000.0" })
                    .collect();
                format!("[{}]", row.join(", "))
            })
            .collect();
        format!("[[{}]]", rows.join(", "))
    });
    let ids = segments.map(|seg| format!("[{}]", seg.map(|id| format!("{id}.0")).join(", ")));
    same_training(
        training_program(
            4,
            &format!("tensor([{}])", ids.join(", ")),
            &[
                "let a = scaled_dot_product_attention_packed(q, k, v, 0.7, mask)",
                "return scaled_dot_product_attention_packed(q, k, a, 0.7, mask)",
            ],
        ),
        training_program(
            4,
            &format!("tensor([{}])", rows.join(", ")),
            &[
                &format!("let a = {}", written_out("k", "v", Some("mask"))),
                &format!("return {}", written_out("k", "a", Some("mask"))),
            ],
        ),
    );
}
