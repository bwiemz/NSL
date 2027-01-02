//! Mini-batched transformers: `embedding_lookup` on N-D token ids, `reshape`
//! with one `-1`, and the stdlib `Attention`, `TransformerBlock` and
//! `PositionalEmbedding` on `[batch, seq, dim]`.
//!
//! The reference values are PyTorch 2.x with the same weights
//! (`nn.functional`, `gelu(approximate="tanh")`, the same -1e9 causal mask).

use std::process::Command;

fn repo_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

struct Run {
    ok: bool,
    stdout: String,
    stderr: String,
}

fn run(tag: &str, flags: &[&str], src: &str) -> Run {
    let dir = std::env::temp_dir().join(format!("nsl_batched_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let prog = dir.join("p.nsl");
    std::fs::write(&prog, src).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["run", "--target", "cpu"])
        .args(flags)
        .arg(&prog)
        .current_dir(&dir)
        .env("NSL_STDLIB_PATH", repo_root().join("stdlib"))
        .output()
        .expect("spawn nsl run");
    let _ = std::fs::remove_dir_all(&dir);
    Run {
        ok: out.status.success(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn run_ok(tag: &str, flags: &[&str], src: &str) -> Run {
    let r = run(tag, flags, src);
    assert!(r.ok, "[{tag}] failed:\n{}\n{}", r.stdout, r.stderr);
    r
}

fn numbers(line: &str) -> Vec<f64> {
    line.split(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | 'e' | '+')))
        .filter_map(|t| t.parse().ok())
        .collect()
}

/// The numbers on the line following `@@name`.
fn section(out: &str, name: &str) -> Vec<f64> {
    let marker = format!("@@{name}");
    let mut lines = out.lines();
    lines.find(|l| *l == marker).unwrap_or_else(|| panic!("no section {name} in:\n{out}"));
    let line = lines.next().unwrap_or_else(|| panic!("section {name} is empty:\n{out}"));
    numbers(line.strip_prefix("tensor(").unwrap_or(line))
}

fn assert_close(tag: &str, got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "[{tag}] {got:?} vs {want:?}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol, "[{tag}] element {i}: {g} vs {w}\n{got:?}\n{want:?}");
    }
}

// ---------------------------------------------------------------------------
// The stdlib transformer block on a batch, against PyTorch
// ---------------------------------------------------------------------------

/// `(model field, shape)`, in the order that seeds each one's values.
const PARAMS: &[(&str, &[usize])] = &[
    ("embed.weight", &[5, 4]),
    ("pos.pe", &[3, 4]),
    ("block.norm1.weight", &[4]),
    ("block.norm1.bias", &[4]),
    ("block.attn.q_proj", &[4, 4]),
    ("block.attn.k_proj", &[4, 4]),
    ("block.attn.v_proj", &[4, 4]),
    ("block.attn.out_proj", &[4, 4]),
    ("block.norm2.weight", &[4]),
    ("block.norm2.bias", &[4]),
    ("block.mlp.w1", &[16, 4]),
    ("block.mlp.b1", &[16]),
    ("block.mlp.w2", &[4, 16]),
    ("block.mlp.b2", &[4]),
    ("norm.weight", &[4]),
    ("norm.bias", &[4]),
    ("head.w", &[5, 4]),
    ("head.b", &[5]),
];

/// The program's header: a model built from the stdlib layers with every
/// weight set to `(((7j + 3i) mod 11) - 5) / 10`, and a `[2, 3]` batch.
fn transformer_program() -> String {
    let mut src = String::from(
        "from nsl.nn.layers import Embedding, Linear\n\
         from nsl.nn.norms import LayerNorm\n\
         from nsl.nn.position import PositionalEmbedding\n\
         from nsl.nn.transformer import TransformerBlock\n\
         from nsl.nn.losses import cross_entropy\n\
         \n\
         model LM(vocab: int, dim: int, heads: int, seq: int):\n\
         \x20   embed: Embedding = Embedding(vocab, dim)\n\
         \x20   pos: PositionalEmbedding = PositionalEmbedding(seq, dim)\n\
         \x20   block: TransformerBlock = TransformerBlock(dim, heads)\n\
         \x20   norm: LayerNorm = LayerNorm(dim)\n\
         \x20   head: Linear = Linear(dim, vocab)\n\
         \n\
         \x20   fn forward(self, ids: Tensor) -> Tensor:\n\
         \x20       let x = self.embed.forward(ids)\n\
         \x20       let x = self.pos.forward(x)\n\
         \x20       let x = self.block.forward(x)\n\
         \x20       let x = self.norm.forward(x)\n\
         \x20       return self.head.forward(x)\n\
         \n\
         let m = LM(5, 4, 2, 3)\n",
    );
    for (i, (name, shape)) in PARAMS.iter().enumerate() {
        let n: usize = shape.iter().product();
        src.push_str(&format!("let p{i} = zeros([{n}])\n"));
        for j in 0..n {
            let v = (((j * 7 + i * 3) % 11) as i64 - 5) as f64 * 0.1;
            src.push_str(&format!("p{i}[{j}] = {v:.1}\n"));
        }
        let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
        src.push_str(&format!("m.{name} = p{i}.reshape([{}])\n", dims.join(", ")));
    }
    for (name, values) in [("ids", [0, 3, 1, 4, 4, 2]), ("tgt", [1, 2, 3, 0, 4, 1])] {
        src.push_str(&format!("let {name}_flat = zeros([6])\n"));
        for (j, v) in values.iter().enumerate() {
            src.push_str(&format!("{name}_flat[{j}] = {v}.0\n"));
        }
        src.push_str(&format!("let {name} = {name}_flat.reshape([2, -1])\n"));
    }
    src
}

/// Parameters whose gradients are compared, with their PyTorch values.
const TORCH_GRADS: &[(&str, &[f64])] = &[
    ("embed.weight", TORCH_GRAD_EMBED),
    ("pos.pe", TORCH_GRAD_PE),
    ("block.attn.q_proj", TORCH_GRAD_Q_PROJ),
    ("block.attn.v_proj", TORCH_GRAD_V_PROJ),
    ("block.norm1.weight", TORCH_GRAD_NORM1_W),
    ("block.mlp.w1", TORCH_GRAD_W1),
];

fn check_against_torch(tag: &str, flags: &[&str]) {
    let mut src = transformer_program();
    src.push_str(
        "let logits = m.forward(ids)\n\
         print(\"@@shape\")\n\
         print(logits.shape)\n\
         print(\"@@logits\")\n\
         print(logits)\n\
         print(\"@@loss\")\n\
         print(cross_entropy(logits.reshape([-1, 5]), tgt.reshape([-1])))\n",
    );
    for (i, (name, _)) in TORCH_GRADS.iter().enumerate() {
        src.push_str(&format!(
            "let (l{i}, g{i}) = grad(m.{name}):\n\
             \x20   let out = m.forward(ids)\n\
             \x20   cross_entropy(out.reshape([-1, 5]), tgt.reshape([-1]))\n\
             print(\"@@{name}\")\n\
             print(g{i})\n"
        ));
    }
    let r = run_ok(tag, flags, &src);
    assert_eq!(section(&r.stdout, "shape"), [2.0, 3.0, 5.0]);
    assert_close(&format!("{tag} logits"), &section(&r.stdout, "logits"), TORCH_LOGITS, 2e-6);
    assert_close(&format!("{tag} loss"), &section(&r.stdout, "loss"), TORCH_LOSS, 2e-6);
    for (name, want) in TORCH_GRADS {
        assert_close(&format!("{tag} d/{name}"), &section(&r.stdout, name), want, 1e-6);
    }
}

#[test]
fn batched_transformer_block_matches_torch_under_tape_ad() {
    check_against_torch("torch_tape", &[]);
}

/// Source AD has no rule for `causal_mask`, so this block runs on the tape
/// with a message. Whatever path is taken, the gradients must be the same.
#[test]
fn batched_transformer_block_matches_torch_with_source_ad_requested() {
    check_against_torch("torch_sad", &["--source-ad"]);
}

/// Plain SGD with lr 1 moves every weight by minus its gradient, all from one
/// backward pass through the train block.
#[test]
fn batched_train_step_applies_the_torch_gradients() {
    for (tag, flags) in [("step_tape", &[][..]), ("step_sad", &["--source-ad"][..])] {
        let mut src = transformer_program();
        for (i, (name, _)) in TORCH_GRADS.iter().enumerate() {
            src.push_str(&format!("let before{i} = m.{name}.clone()\n"));
        }
        src.push_str(
            "train(model = m, epochs = 1):\n\
             \x20   optimizer: SGD(lr = 1.0)\n\
             \x20   step(batch):\n\
             \x20       let out = m.forward(ids)\n\
             \x20       let loss = cross_entropy(out.reshape([-1, 5]), tgt.reshape([-1]))\n",
        );
        for (i, (name, _)) in TORCH_GRADS.iter().enumerate() {
            src.push_str(&format!("print(\"@@{name}\")\nprint(before{i} - m.{name})\n"));
        }
        let r = run_ok(tag, flags, &src);
        for (name, want) in TORCH_GRADS {
            assert_close(&format!("{tag} d/{name}"), &section(&r.stdout, name), want, 1e-6);
        }
    }
}

/// An attention block source AD can trace: the mask is an argument, the ids are
/// `[batch, seq]` and the reshapes use `-1`. Source AD must take it (no
/// fallback) and agree with the tape, which the tests above tie to PyTorch.
#[test]
fn source_ad_differentiates_a_batched_attention_block() {
    let src = "\
from nsl.nn.losses import cross_entropy

model M():
    emb: Tensor = sigmoid(arange(0.0, 20.0, 1.0).reshape([5, 4]) * full([1], 0.3)) - full([1], 0.5)
    q: Tensor = sigmoid(arange(0.0, 16.0, 1.0).reshape([4, 4]) * full([1], 0.2)) - full([1], 0.4)
    k: Tensor = sigmoid(arange(0.0, 16.0, 1.0).reshape([4, 4]) * full([1], 0.5)) - full([1], 0.6)
    v: Tensor = sigmoid(arange(0.0, 16.0, 1.0).reshape([4, 4]) * full([1], 0.1)) - full([1], 0.3)
    head: Tensor = sigmoid(arange(0.0, 20.0, 1.0).reshape([5, 4]) * full([1], 0.4)) - full([1], 0.5)

    fn forward(self, ids: Tensor, mask: Tensor) -> Tensor:
        let x = embedding_lookup(self.emb, ids)
        let s = x.shape
        let seq_len = s[-2]
        let q = (x @ self.q).reshape([-1, seq_len, 2, 2]).transpose(1, 2)
        let k = (x @ self.k).reshape([-1, seq_len, 2, 2]).transpose(1, 2)
        let v = (x @ self.v).reshape([-1, seq_len, 2, 2]).transpose(1, 2)
        let attn = softmax(q @ k.transpose(-2, -1) + mask, -1)
        let out = (attn @ v).transpose(1, 2).reshape(s)
        return (x + out) @ self.head.transpose(0, 1)

let m = M()
let flat = zeros([6])
flat[1] = 3.0
flat[2] = 1.0
flat[3] = 4.0
flat[4] = 4.0
flat[5] = 2.0
let ids = flat.reshape([2, -1])
let tgt = zeros([6])
tgt[0] = 1.0
tgt[1] = 2.0
tgt[2] = 3.0
tgt[4] = 4.0
tgt[5] = 1.0
let mask = causal_mask(3)
train(model = m, epochs = 1):
    optimizer: SGD(lr = 1.0)
    step(batch):
        let logits = m.forward(ids, mask)
        let loss = cross_entropy(logits.reshape([-1, 5]), tgt)
print(\"@@emb\")
print(m.emb)
print(\"@@q\")
print(m.q)
print(\"@@k\")
print(m.k)
print(\"@@v\")
print(m.v)
print(\"@@head\")
print(m.head)
";
    let tape = run_ok("attn_tape", &[], src);
    let sad = run_ok("attn_sad", &["--source-ad"], src);
    assert!(sad.stderr.contains("5/5 trainable tensor params connected"), "{}", sad.stderr);
    assert!(!sad.stderr.contains("falling back to tape"), "{}", sad.stderr);
    for name in ["emb", "q", "k", "v", "head"] {
        assert_close(name, &section(&sad.stdout, name), &section(&tape.stdout, name), 1e-6);
    }
}

// ---------------------------------------------------------------------------
// The layers on a batch: rows are independent, positions are causal
// ---------------------------------------------------------------------------

#[test]
fn attention_treats_each_batch_row_as_its_own_sequence() {
    let r = run_ok(
        "rows",
        &["--seed", "3"],
        "from nsl.nn.attention import Attention\n\
         let m = Attention(8, 2)\n\
         let x = randn([2, 3, 8])\n\
         let y = m.forward(x)\n\
         print(\"@@shape\")\n\
         print(y.shape)\n\
         for i in range(2):\n\
         \x20   let alone = m.forward(x.slice(0, i, i + 1).reshape([3, 8]))\n\
         \x20   assert_close(y.slice(0, i, i + 1).reshape([3, 8]), alone, 0.000001, 0.000001)\n\
         # two leading dimensions fold into the batch and come back\n\
         let z = m.forward(x.reshape([1, 2, 3, 8]))\n\
         print(\"@@shape4\")\n\
         print(z.shape)\n\
         assert_close(z.reshape([2, 3, 8]), y, 0.000001, 0.000001)\n\
         # a later position changes nothing before it\n\
         let w = x.clone()\n\
         for j in range(8):\n\
         \x20   w[1, 2, j] = 1.0\n\
         let yw = m.forward(w)\n\
         assert_close(yw.slice(0, 1, 2).slice(1, 0, 2), y.slice(0, 1, 2).slice(1, 0, 2), 0.000001, 0.000001)\n\
         assert_close(yw.slice(0, 0, 1), y.slice(0, 0, 1), 0.000001, 0.000001)\n\
         print(\"@@changed\")\n\
         print(sum((yw - y) * (yw - y)).item() > 0.000001)\n",
    );
    assert_eq!(section(&r.stdout, "shape"), [2.0, 3.0, 8.0]);
    assert_eq!(section(&r.stdout, "shape4"), [1.0, 2.0, 3.0, 8.0]);
    assert!(r.stdout.contains("@@changed\ntrue"), "{}", r.stdout);
}

/// `seq_len` was read from `x.shape[0]`, the batch size: with a batch of one,
/// every position silently got the embedding of position 0.
#[test]
fn positional_embedding_numbers_the_positions_not_the_batch_rows() {
    let r = run_ok(
        "positions",
        &[],
        "from nsl.nn.position import PositionalEmbedding\n\
         let m = PositionalEmbedding(4, 2)\n\
         m.pe = arange(0.0, 8.0, 1.0).reshape([4, 2])\n\
         print(\"@@one\")\n\
         print(m.forward(zeros([1, 3, 2])))\n\
         print(\"@@two\")\n\
         print(m.forward(zeros([2, 3, 2])))\n\
         print(\"@@flat\")\n\
         print(m.forward(zeros([3, 2])))\n",
    );
    let one = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    assert_eq!(section(&r.stdout, "one"), one);
    assert_eq!(section(&r.stdout, "two"), [one, one].concat());
    assert_eq!(section(&r.stdout, "flat"), one);
}

#[test]
fn attention_refuses_a_dim_its_heads_do_not_divide() {
    // 9 rows of 4 positions and dim 10 split in 3 heads of 3 would fit an
    // inferred batch size of 10.
    let r = run(
        "heads",
        &[],
        "from nsl.nn.attention import Attention\n\
         let m = Attention(10, 3)\n\
         print(m.forward(randn([9, 4, 10])).shape)\n",
    );
    assert!(!r.ok, "{}", r.stdout);
    assert!(r.stderr.contains("dim must be divisible by num_heads"), "{}", r.stderr);
}

/// The batch size is inferred with a `-1`, which has no answer for an empty
/// sequence.
#[test]
fn attention_and_positions_accept_an_empty_sequence() {
    for flags in [&[][..], &["--source-ad"][..]] {
        let r = run_ok(
            "empty_seq",
            flags,
            "from nsl.nn.attention import Attention\n\
             from nsl.nn.position import PositionalEmbedding\n\
             let a = Attention(8, 2)\n\
             let p = PositionalEmbedding(4, 8)\n\
             print(\"@@one\")\n\
             print(a.forward(p.forward(zeros([0, 8]))).shape)\n\
             print(\"@@batch\")\n\
             print(a.forward(p.forward(zeros([2, 0, 8]))).shape)\n",
        );
        assert_eq!(section(&r.stdout, "one"), [0.0, 8.0]);
        assert_eq!(section(&r.stdout, "batch"), [2.0, 0.0, 8.0]);
    }
}

#[test]
fn attention_and_positions_refuse_a_tensor_without_a_sequence_axis() {
    for (tag, module, ctor) in [
        ("attention", "attention", "Attention(8, 2)"),
        ("position", "position", "PositionalEmbedding(16, 8)"),
    ] {
        let class = ctor.split('(').next().unwrap();
        let r = run(
            tag,
            &[],
            &format!("from nsl.nn.{module} import {class}\nlet m = {ctor}\nprint(m.forward(zeros([8])))\n"),
        );
        assert!(!r.ok, "[{tag}] {}", r.stdout);
        assert!(r.stderr.contains(&format!("{class}: x must be [seq_len, dim]")), "[{tag}] {}", r.stderr);
    }
}

/// `slice` stops at the end of the table, so a table of one row was broadcast
/// to every position.
#[test]
fn positional_embedding_refuses_a_sequence_longer_than_its_table() {
    for (tag, rows) in [("one_row", 1), ("two_rows", 2)] {
        let r = run(
            tag,
            &[],
            &format!(
                "from nsl.nn.position import PositionalEmbedding\n\
                 let m = PositionalEmbedding({rows}, 4)\n\
                 print(m.forward(zeros([2, 3, 4])))\n"
            ),
        );
        assert!(!r.ok, "[{tag}] {}", r.stdout);
        assert!(r.stderr.contains("the sequence is longer than max_seq"), "[{tag}] {}", r.stderr);
    }
}

// ---------------------------------------------------------------------------
// embedding_lookup on N-D ids
// ---------------------------------------------------------------------------

/// Row `r` of the table is `[2r, 2r + 1]`.
const TABLE: &str = "\
let w = arange(0.0, 8.0, 1.0).reshape([4, 2])
let ids = zeros([4])
ids[0] = 3.0
ids[1] = 1.0
ids[2] = 1.0
ids[3] = 0.0
";

#[test]
fn embedding_lookup_returns_ids_shape_plus_row_width() {
    let mut src = String::from(TABLE);
    src.push_str(
        "let two = ids.reshape([2, 2])\n\
         let a = embedding_lookup(w, two)\n\
         print(\"@@a_shape\")\n\
         print(a.shape)\n\
         print(\"@@a\")\n\
         print(a)\n\
         let b = embedding_lookup(w, ids.reshape([2, 1, 2]))\n\
         print(\"@@b_shape\")\n\
         print(b.shape)\n\
         print(\"@@b\")\n\
         print(b)\n\
         # a strided view of the ids is read in its own order\n\
         print(\"@@t\")\n\
         print(embedding_lookup(w, arange(0.0, 4.0, 1.0).reshape([2, 2]).transpose(0, 1)))\n\
         print(\"@@empty\")\n\
         print(embedding_lookup(w, ids.reshape([2, 2]).slice(0, 0, 0)).shape)\n",
    );
    let r = run_ok("nd", &[], &src);
    let flat = [6.0, 7.0, 2.0, 3.0, 2.0, 3.0, 0.0, 1.0];
    assert_eq!(section(&r.stdout, "a_shape"), [2.0, 2.0, 2.0]);
    assert_eq!(section(&r.stdout, "a"), flat);
    assert_eq!(section(&r.stdout, "b_shape"), [2.0, 1.0, 2.0, 2.0]);
    assert_eq!(section(&r.stdout, "b"), flat);
    // [[0, 1], [2, 3]] transposed picks rows 0, 2, 1, 3.
    assert_eq!(section(&r.stdout, "t"), [0.0, 1.0, 4.0, 5.0, 2.0, 3.0, 6.0, 7.0]);
    assert_eq!(section(&r.stdout, "empty"), [0.0, 2.0, 2.0]);
}

/// d/dw of `sum(lookup(w, ids) * c)` puts `c`'s rows on the rows picked, adding
/// where an id repeats (row 1 is picked twice).
#[test]
fn embedding_gradient_on_2d_ids_adds_repeated_rows() {
    let mut src = String::from(TABLE);
    src.push_str(
        "let c = arange(1.0, 9.0, 1.0).reshape([2, 2, 2])\n\
         let (loss, g) = grad(w):\n\
         \x20   sum(embedding_lookup(w, ids.reshape([2, 2])) * c)\n\
         print(\"@@g\")\n\
         print(g)\n",
    );
    for (tag, flags) in [("g_tape", &[][..]), ("g_sad", &["--source-ad"][..])] {
        let r = run_ok(tag, flags, &src);
        // ids 3, 1, 1, 0 take rows [1,2], [3,4], [5,6], [7,8] of c.
        assert_eq!(section(&r.stdout, "g"), [7.0, 8.0, 8.0, 10.0, 0.0, 0.0, 1.0, 2.0], "{tag}");
    }
}

#[test]
fn embedding_lookup_refuses_an_out_of_range_id_in_a_batch() {
    let r = run(
        "range",
        &[],
        "let w = zeros([4, 2])\n\
         let ids = full([2, 3], 1.0)\n\
         ids[1, 2] = 4.0\n\
         print(embedding_lookup(w, ids))\n",
    );
    assert!(!r.ok, "{}", r.stdout);
    assert!(r.stderr.contains("index 4 at position 5 is out of bounds"), "{}", r.stderr);
}

/// The rows of a 2-byte table were copied 8 bytes per element, which printed
/// unrelated memory.
#[test]
fn embedding_lookup_reads_an_fp16_table_at_its_own_width() {
    let mut src = String::from(TABLE);
    src.push_str(
        "print(\"@@h\")\n\
         print(embedding_lookup(w.to(fp16), ids).to(f32))\n",
    );
    let r = run_ok("fp16", &[], &src);
    assert_eq!(section(&r.stdout, "h"), [6.0, 7.0, 2.0, 3.0, 2.0, 3.0, 0.0, 1.0]);
}

/// The ids are read where they lie: 16M of them and their rows of one f32 are
/// 128 MB, and a copy of the ids as i64 would be 128 MB more.
#[cfg(target_os = "linux")]
#[test]
fn embedding_lookup_takes_no_copy_of_its_ids() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("p.nsl"),
        "let w = full([100, 1], 1.0)\n\
         let ids = full([16000000], 31.0)\n\
         print(embedding_lookup(w, ids).sum().item())\n",
    )
    .unwrap();
    let build = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["build", "-o", "prog", "p.nsl"])
        .current_dir(dir.path())
        .env("NSL_STDLIB_PATH", repo_root().join("stdlib"))
        .output()
        .expect("spawn nsl build");
    assert!(build.status.success(), "{}", String::from_utf8_lossy(&build.stderr));
    let out = Command::new("sh")
        .args(["-c", "ulimit -v 200000; exec ./prog"])
        .current_dir(dir.path())
        .env("MALLOC_ARENA_MAX", "1")
        .env("NSL_CPU_THREADS", "1")
        .output()
        .unwrap();
    assert!(
        out.status.success() && out.stdout == b"16000000\n",
        "{:?}\n{}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

// ---------------------------------------------------------------------------
// reshape with one -1
// ---------------------------------------------------------------------------

#[test]
fn reshape_infers_one_dimension() {
    let r = run_ok(
        "infer",
        &[],
        "let a = arange(0.0, 12.0, 1.0)\n\
         print(\"@@a\")\n\
         print(a.reshape([2, -1]).shape)\n\
         print(\"@@b\")\n\
         print(a.reshape([-1, 2, 3]).shape)\n\
         print(\"@@c\")\n\
         print(a.reshape([3, -1]).transpose(0, 1).reshape([-1]))\n\
         print(\"@@z\")\n\
         print(zeros([0, 4]).reshape([-1, 2]).shape)\n",
    );
    assert_eq!(section(&r.stdout, "a"), [2.0, 6.0]);
    assert_eq!(section(&r.stdout, "b"), [2.0, 2.0, 3.0]);
    assert_eq!(
        section(&r.stdout, "c"),
        [0.0, 4.0, 8.0, 1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0]
    );
    assert_eq!(section(&r.stdout, "z"), [0.0, 2.0]);
}

/// Under `--source-ad` a `-1` in a shape list was lowered as a tensor and the
/// list received its handle.
#[test]
fn reshape_with_minus_one_differentiates_under_both_ad_modes() {
    let src = "\
model M():
    w: Tensor = arange(1.0, 5.0, 1.0).reshape([2, 2])

    fn forward(self, x: Tensor) -> Tensor:
        let h = x.reshape([-1, 2]) @ self.w
        return h.reshape([2, -1])

let m = M()
let x = arange(0.0, 8.0, 1.0).reshape([2, 2, 2])
let c = arange(0.0, 8.0, 1.0).reshape([2, 4])
let (loss, g) = grad(m.w):
    sum(m.forward(x) * c)
print(\"@@g\")
print(g)
";
    for (tag, flags) in [("m1_tape", &[][..]), ("m1_sad", &["--source-ad"][..])] {
        let r = run_ok(tag, flags, src);
        // x^T c with both read as [4, 2].
        assert_eq!(section(&r.stdout, "g"), [56.0, 68.0, 68.0, 84.0], "{tag}");
        assert!(!r.stderr.contains("falling back to tape"), "[{tag}] {}", r.stderr);
    }
}

#[test]
fn reshape_refuses_a_shape_it_cannot_infer() {
    for (tag, shape, want) in [
        ("two", "[-1, -1]", "only one dimension can be -1"),
        ("negative", "[-2, -6]", "-2 is not a valid dimension"),
        ("remainder", "[5, -1]", "cannot reshape tensor of size 12 into shape [5, -1]"),
        ("zero", "[0, -1]", "cannot reshape tensor of size 12 into shape [0, -1]"),
        ("count", "[5, 2]", "cannot reshape tensor of size 12 into shape of size 10"),
    ] {
        let r = run(tag, &[], &format!("print(arange(0.0, 12.0, 1.0).reshape({shape}))\n"));
        assert!(!r.ok, "[{tag}] {}", r.stdout);
        assert!(r.stderr.contains(want), "[{tag}] {}", r.stderr);
    }
    let r = run("ambiguous", &[], "print(zeros([0]).reshape([0, -1]))\n");
    assert!(!r.ok, "{}", r.stdout);
    assert!(r.stderr.contains("ambiguous"), "{}", r.stderr);
}

// ---------------------------------------------------------------------------
// PyTorch reference values
// ---------------------------------------------------------------------------

const TORCH_LOGITS: &[f64] = &[
    0.1559261, -0.6982543, 0.3602628, 0.6262904, -0.5354006, 0.08239363, -0.4732735, 0.3091889,
    0.5334508, -0.5640159, 0.06039307, -0.4686018, 0.226833, 0.4923736, -0.7067271, 0.1897978,
    -0.7719893, 0.3135472, 0.3686313, -0.6627034, 0.1686926, -0.5239232, 0.4811314, 0.338238,
    -0.3064297, 0.06676489, -0.5002072, 0.2101036, 0.4732836, -0.7465577,
];
const TORCH_LOSS: &[f64] = &[1.742606];
const TORCH_GRAD_EMBED: &[f64] = &[
    -0.007264712, 0.02862213, -0.009680092, -0.01167734, 0.01185182, -0.008740656, 0.007666084,
    -0.01077724, -0.0472592, 0.005978662, 0.02216258, 0.01911795, -0.008890324, -0.004280504,
    0.02152568, -0.008354849, -0.04878935, -0.04415484, 0.02415532, 0.06878887,
];
const TORCH_GRAD_PE: &[f64] = &[
    -0.02242291, 0.01716961, -0.01087325, 0.01612654, -0.04252148, -0.03698282, 0.04687416,
    0.03263015, -0.03540738, -0.002761994, 0.02982867, 0.008340701,
];
const TORCH_GRAD_Q_PROJ: &[f64] = &[
    0.0001996406, 0.0001315547, -0.00013987, -9.141391e-05, 0.0001878339, -0.0001201235,
    0.0002846764, -0.0001294843, -0.000185734, -0.0001192888, 9.952045e-05, -3.667878e-06,
    0.0001148096, 0.0001065934, -0.0001348809, -5.602201e-05,
];
const TORCH_GRAD_V_PROJ: &[f64] = &[
    -0.0233656, 0.01222021, 0.02014037, 0.01223921, 0.01887894, -0.005353645, -0.03331758,
    -0.005391175, 0.03062137, -0.01336266, -0.02802861, -0.01357999, -0.01898283, 0.00852435,
    0.01758687, 0.008524347,
];
const TORCH_GRAD_NORM1_W: &[f64] = &[-0.01369471, 0.01803011, 0.009860814, -0.01723267];
const TORCH_GRAD_W1: &[f64] = &[
    0.001207751, 0.0008560898, 0.001150302, 0.0006348569, -0.0171333, -0.003333433, -0.01815584,
    0.008163406, -0.0003872607, -0.001984657, -0.0002107298, -0.003282924, 0.009550781,
    0.00934876, 0.01265074, -0.0006662447, -0.01779378, -0.004920212, -0.01572791, 0.002058232,
    3.033802e-05, -0.006323949, 0.002311798, -0.00654977, 0.008610561, 0.006864851, 0.0107014,
    0.0002600038, -0.0003289261, -0.002301567, -0.008304506, 0.003573455, 0.001081202,
    0.001072388, 0.00254855, -0.001544525, 0.009921816, 0.008929403, 0.01272119, 0.0002070094,
    -0.001172769, -0.003219168, -0.007119091, 0.003181076, 0.001207751, 0.0008560898,
    0.001150302, 0.0006348569, -0.0171333, -0.003333433, -0.01815584, 0.008163406,
    -0.0003872607, -0.001984657, -0.0002107298, -0.003282924, 0.009550781, 0.00934876,
    0.01265074, -0.0006662447, -0.01779378, -0.004920212, -0.01572791, 0.002058232,
];
