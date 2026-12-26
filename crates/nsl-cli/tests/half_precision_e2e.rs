//! fp16 and bf16 programs on the CPU.
//!
//! Reductions, many unary ops, softmax, matmul and broadcast gradients used
//! to stop with `data_f64() called on non-f64 tensor` or `unsupported
//! dtype`. Every expected line here is what PyTorch prints for the same
//! computation on the CPU. The runtime's op-by-op sweep is
//! `nsl-runtime/tests/half_precision_ops.rs`.

use std::process::Command;

fn run_nsl(tag: &str, src: &str) -> Vec<String> {
    run_nsl_with(tag, src, &[], &[])
}

/// [`run_nsl`] with extra `nsl run` flags and environment variables.
fn run_nsl_with(tag: &str, src: &str, flags: &[&str], env: &[(&str, &str)]) -> Vec<String> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");
    let tmp = std::env::temp_dir().join(format!("nsl_half_{}_{tag}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("temp dir");
    let program = tmp.join("prog.nsl");
    std::fs::write(&program, src).expect("write program");
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .arg("run")
        .args(flags)
        .arg(&program)
        .envs(env.iter().copied())
        .current_dir(&tmp)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl run");
    std::fs::remove_dir_all(&tmp).ok();
    assert!(
        out.status.success(),
        "{tag} exited {:?}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_owned)
        .collect()
}

fn check(tag: &str, template: &str, expected: &[&str]) {
    for dtype in ["fp16", "bf16"] {
        let out = run_nsl(&format!("{tag}_{dtype}"), &template.replace("DT", dtype));
        assert_eq!(out, expected, "{tag} on {dtype}");
    }
}

#[test]
fn reductions_and_unary_ops() {
    check(
        "forward",
        "\
let x = (ones([2, 2]) * 2.0).to(DT)
print(x.sum())
print(abs(x))
print(reduce_max(x, 1, false))
print(x.mean(0))
print(relu(-x))
print(softmax(x, 1))
print(x @ x)
",
        &[
            "8.0",
            "tensor([[2.0, 2.0], [2.0, 2.0]])",
            "tensor([2.0, 2.0])",
            "tensor([2.0, 2.0])",
            "tensor([[0.0, 0.0], [0.0, 0.0]])",
            "tensor([[0.5, 0.5], [0.5, 0.5]])",
            "tensor([[8.0, 8.0], [8.0, 8.0]])",
        ],
    );
}

#[test]
fn broadcast_and_max_gradients() {
    check(
        "grad",
        "\
let w = (ones([2]) * 2.0).to(DT)
let x = ones([2, 2]).to(DT)
let (a, g) = grad(w):
    sum(x * w)
print(g)
let (b, h) = grad(w):
    sum((x * w).to(f32))
print(h)
let m = (ones([2, 2]) * 2.0).to(DT)
let (c, k) = grad(m):
    (m * x).max()
print(c)
print(k)
",
        &[
            "tensor([2.0, 2.0])",
            "tensor([2.0, 2.0])",
            "2.0",
            "tensor([[0.25, 0.25], [0.25, 0.25]])",
        ],
    );
}

/// Adding 5000 ones up in fp16 itself would stop at 2048, and in bf16 at 256.
#[test]
fn long_reductions_do_not_add_up_in_half_precision() {
    let program = "\
let x = ones([5000, 2]).to(DT)
print(x.sum(0))
print(x.mean())
let w = ones([2]).to(DT)
let (loss, g) = grad(w):
    sum((x * w).to(f32))
print(loss)
print(g)
";
    assert_eq!(
        run_nsl("long_fp16", &program.replace("DT", "fp16")),
        ["tensor([5000.0, 5000.0])", "1.0", "10000.0", "tensor([5000.0, 5000.0])"]
    );
    // bf16 holds 5000 as 4992.
    assert_eq!(
        run_nsl("long_bf16", &program.replace("DT", "bf16")),
        ["tensor([4992.0, 4992.0])", "1.0", "10000.0", "tensor([4992.0, 4992.0])"]
    );
}

#[test]
fn a_model_with_half_weights_trains() {
    let program = "\
from nsl.nn.losses import mse_loss

model Linear:
    w: Tensor = (ones([2, 1]) * 0.5).to(DT)

    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

let m = Linear()
let x = ones([4, 2]).to(DT)
let y = zeros([4, 1]).to(DT)

train(model = m, epochs = 3):
    optimizer: AdamW(lr = 0.01, weight_decay = 0.01)
    step(batch):
        let pred = m.forward(x)
        let loss = mse_loss(pred, y)
    callbacks:
        on_step(step, loss):
            print(loss)

print(m.w)
";
    assert_eq!(
        run_nsl("train_fp16", &program.replace("DT", "fp16")),
        ["1.0", "0.9604492", "0.9213867", "tensor([[0.4699707], [0.4699707]])"]
    );
    assert_eq!(
        run_nsl("train_bf16", &program.replace("DT", "bf16")),
        ["1.0", "0.9609375", "0.921875", "tensor([[0.47070313], [0.47070313]])"]
    );
}

/// fp16 values below 6.1e-5 in magnitude are subnormal. They were read as
/// half their value, so elementwise results and gradients of that size were
/// too small by half.
#[test]
fn fp16_subnormals_keep_their_value() {
    let out = run_nsl(
        "subnormal_fp16",
        "\
let x = (arange(1, 6) * 0.00001).to(fp16)
print(x * 1000.0)
print((x + x) * 1000.0)
print(x.to(f32) * 1000.0)
let w = ones([3]).to(fp16)
let c = tensor([0.00001, 0.00002, 0.00004]).to(fp16)
let (l, g) = grad(w):
    sum(w * c)
print(g.to(f32) * 1000.0)
",
    );
    assert_eq!(
        out,
        [
            "tensor([0.010009766, 0.020019531, 0.02998352, 0.040008545, 0.05001831])",
            "tensor([0.020019531, 0.040039063, 0.05996704, 0.08001709, 0.10003662])",
            "tensor([0.01001358, 0.02002716, 0.029981136, 0.039994717, 0.050008297])",
            "tensor([0.01001358, 0.02002716, 0.039994717])",
        ]
    );
}

const CROSS_ENTROPY: &str = "\
from nsl.nn.losses import cross_entropy
let x = tensor([[-4.0, -4.0, -1.5], [1.5, -1.0, 0.5], [-0.5, -0.5, 1.0], [4.0, -4.0, 4.0]]).to(DT)
let t = tensor([0.0, 2.0, -100.0, 1.0])
let (l, g) = grad(x):
    cross_entropy(x, t)
print(l)
print(g)
let (m, h) = grad(x):
    cross_entropy(x, tensor([-100.0, -100.0, -100.0, -100.0]))
print(m)
print(h)
";

const NO_GRADIENT: &str = "tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])";

/// The target mask is f32, so this stopped with a mixed-dtype error. The fp16
/// and bf16 values and gradients are PyTorch's to the bit. PyTorch gives NaN
/// when every target is ignored; NSL gives 0, as it does in f32.
#[test]
fn stdlib_cross_entropy_takes_half_and_double_logits() {
    for (dtype, loss, grad) in [
        (
            "fp16",
            "4.2382813",
            "tensor([[-0.30981445, 0.023483276, 0.28637695], [0.2298584, 0.018875122, -0.24865723], \
             [0.0, 0.0, 0.0], [0.16662598, -0.33325195, 0.16662598]])",
        ),
        (
            "bf16",
            "4.25",
            "tensor([[-0.31054688, 0.0234375, 0.28710938], [0.23046875, 0.018798828, -0.25], \
             [0.0, 0.0, 0.0], [0.16699219, -0.33398438, 0.16699219]])",
        ),
        (
            "f64",
            "4.23895410468413",
            "tensor([[-0.3098301797795983, 0.023503153553735015, 0.28632702622586326], \
             [0.22989069537483453, 0.018870577413490432, -0.2487612727883249], [0.0, 0.0, 0.0], \
             [0.16663871613585407, -0.3332774322717081, 0.16663871613585407]])",
        ),
    ] {
        assert_eq!(
            run_nsl(&format!("ce_{dtype}"), &CROSS_ENTROPY.replace("DT", dtype)),
            [loss, grad, "0.0", NO_GRADIENT],
            "cross_entropy on {dtype}"
        );
    }
}

/// 20000 rows whose losses are 20 sum to 400000, past what fp16 holds.
/// PyTorch gives inf here.
#[test]
fn a_large_half_batch_has_a_finite_cross_entropy() {
    let out = run_nsl(
        "ce_large",
        "\
from nsl.nn.losses import cross_entropy
let x = (ones([20000, 1]) @ tensor([[0.0, 20.0]])).to(fp16)
print(cross_entropy(x, zeros([20000])))
",
    );
    assert_eq!(out, ["20.0"]);
}

/// The count of valid rows was summed in the targets' dtype, where fp16 makes
/// 4099 into 4100 and 70000 into inf (a loss of 0), and bf16 makes 1001 into
/// 1000. PyTorch takes integer targets, so its count is exact.
#[test]
fn half_targets_count_every_valid_row() {
    let program = "\
from nsl.nn.losses import cross_entropy, fused_kl_ce
let x = (ones([70000, 1]) @ tensor([[0.0, 2.0]])).to(DT)
let w = eye(2).to(DT)
let b = zeros([2]).to(DT)
for n in [1001, 4099, 70000]:
    let t = zeros([n]).to(TT)
    print(cross_entropy(x[0:n], t))
    print(fused_kl_ce(x[0:n], w, b, x[0:n], w, b, t, 1.0, 1.0))
";
    for (dtype, loss) in [("f32", "2.126928"), ("fp16", "2.1269531")] {
        for targets in ["fp16", "bf16"] {
            let src = program.replace("DT", dtype).replace("TT", targets);
            let out = run_nsl(&format!("count_{dtype}_{targets}"), &src);
            assert_eq!(out, [loss; 6], "{dtype} logits, {targets} targets");
        }
    }
}

/// The lowering `--source-ad` uses for the cross entropy counted the same way.
#[test]
fn source_ad_counts_every_valid_row_of_half_targets() {
    let program = "\
from nsl.nn.losses import cross_entropy
let x = ones([70000, 1]) @ tensor([[0.0, 2.0]])
let t = zeros([70000]).to(fp16)
let (l, g) = grad(x):
    cross_entropy(x, t)
print(l)
";
    assert_eq!(run_nsl_with("count_sad", program, &["--source-ad"], &[]), ["2.126928"]);
}

/// `fused_kl_ce` multiplied its f32 row mask by the logits' dtype. With
/// `alpha = 1` it is the cross entropy, and with `alpha = 0` and a teacher
/// equal to the student it is 0.
#[test]
fn distillation_loss_takes_half_logits() {
    check(
        "kl",
        "\
from nsl.nn.losses import cross_entropy, fused_kl_ce
let x = eye(3).to(DT)
let w = (eye(3) * 2.0).to(DT)
let b = zeros([3]).to(DT)
let t = tensor([0.0, 1.0, -100.0])
let same = fused_kl_ce(x, w, b, x, w, b, t, 0.0, 2.0)
print(same)
let hard = fused_kl_ce(x, w, b, x, w, b, t, 1.0, 2.0)
let ce = cross_entropy(x @ w, t)
print(hard.to(f32) - ce.to(f32))
",
        &["0.0", "0.0"],
    );
}

/// The stdlib's clamp bound, 0.9999999, is 1.0 in fp16 and bf16, so a
/// saturated prediction gave log(0) and the loss was NaN.
#[test]
fn bce_loss_stays_finite_on_saturated_half_predictions() {
    let program = "\
from nsl.nn.losses import bce_loss
let p = tensor([1.0, 0.0, 1.0, 0.0, 0.5]).to(DT)
let q = tensor([1.0, 0.0, 0.0, 1.0, 0.25]).to(DT)
let (l, g) = grad(p):
    bce_loss(p, q)
print(l)
print(g)
";
    assert_eq!(
        run_nsl("bce_fp16", &program.replace("DT", "fp16")),
        ["6.5507813", "tensor([0.0, 0.0, 0.0, 0.0, 0.19995117])"]
    );
    assert_eq!(
        run_nsl("bce_bf16", &program.replace("DT", "bf16")),
        ["6.5625", "tensor([0.0, 0.0, 0.0, 0.0, 0.20019531])"]
    );
}

/// `LayerNorm` and `RMSNorm` initialise f32 weights. As in PyTorch, they take
/// an fp16 or bf16 input, and the result has the input's dtype.
#[test]
fn half_norms_take_f32_weights() {
    let program = "\
from nsl.nn.norms import LayerNorm, RMSNorm
let x = tensor([[1.0, 2.0, 4.0, -1.0], [0.5, -2.0, 3.0, 0.25]]).to(DT)
let ln = LayerNorm(4)
let rn = RMSNorm(4)
print(ln.forward(x))
print(rn.forward(x))
let w = tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]]).to(DT)
let (a, g) = grad(x):
    sum(ln.forward(x) * w)
print(g)
let (b, h) = grad(x):
    sum(rn.forward(x) * w)
print(h)
";
    assert_eq!(
        run_nsl("norm_fp16", &program.replace("DT", "fp16")),
        [
            "tensor([[-0.27734375, 0.27734375, 1.3867188, -1.3867188], [0.03527832, -1.3759766, 1.4472656, -0.105895996]])",
            "tensor([[0.42651367, 0.85302734, 1.7060547, -0.42651367], [0.27416992, -1.0966797, 1.6445313, 0.13708496]])",
            "tensor([[0.40527344, -0.12805176, -0.08532715, -0.1920166], [-0.2685547, 0.31225586, 0.27978516, -0.32348633]])",
            "tensor([[0.40698242, -0.038757324, -0.07751465, 0.019378662], [0.082336426, 0.76708984, 0.49414063, 0.041168213]])",
        ]
    );
    assert_eq!(
        run_nsl("norm_bf16", &program.replace("DT", "bf16")),
        [
            "tensor([[-0.27734375, 0.27734375, 1.390625, -1.390625], [0.03540039, -1.375, 1.4453125, -0.10595703]])",
            "tensor([[0.42578125, 0.8515625, 1.703125, -0.42578125], [0.2734375, -1.09375, 1.640625, 0.13671875]])",
            "tensor([[0.40625, -0.12792969, -0.08544922, -0.19238281], [-0.26953125, 0.3125, 0.27929688, -0.32421875]])",
            "tensor([[0.40625, -0.03881836, -0.07763672, 0.01940918], [0.08251953, 0.765625, 0.49414063, 0.041259766]])",
        ]
    );
}

/// The causal mask and the head scale are f32, as are the rotary tables. The
/// forward values are PyTorch's to the bit.
#[test]
fn stdlib_attention_and_rotary_positions_take_half_tensors() {
    let program = "\
from nsl.nn.attention import Attention
from nsl.nn.rope import RotaryEmbedding
let a = Attention(4, 2)
a.q_proj = eye(4).to(DT)
a.k_proj = eye(4).to(DT)
a.v_proj = eye(4).to(DT)
a.out_proj = eye(4).to(DT)
let x = tensor([[1.0, 0.0, 2.0, -1.0], [0.0, 1.0, 1.0, 1.0], [-2.0, 0.5, 0.0, 1.0]]).to(DT)
let (l, g) = grad(x):
    sum(a.forward(x))
print(a.forward(x))
print(g.shape)
let r = RotaryEmbedding(4, 8, 10000.0)
let v = (ones([1, 1, 2, 4]) * 0.5).to(DT)
let p = tensor([[1.0, 3.0]])
let (m, h) = grad(v):
    sum(r.forward_with_positions(v, p))
print(r.forward_with_positions(v, p))
print(h)
";
    assert_eq!(
        run_nsl("attn_fp16", &program.replace("DT", "fp16")),
        [
            "tensor([[1.0, 0.0, 2.0, -1.0], [0.33032227, 0.6699219, 1.3300781, 0.3395996], [-1.8369141, 0.52685547, 0.66259766, 0.7832031]])",
            "[3, 4]",
            "tensor([[[[-0.15063477, 0.49487305, 0.69091797, 0.5048828], [-0.5654297, 0.48486328, -0.4243164, 0.51464844]]]])",
            "tensor([[[[1.3818359, 1.0097656, -0.30126953, 0.9897461], [-0.8486328, 1.0292969, -1.1308594, 0.96972656]]]])",
        ]
    );
    assert_eq!(
        run_nsl("attn_bf16", &program.replace("DT", "bf16")),
        [
            "tensor([[1.0, 0.0, 2.0, -1.0], [0.33007813, 0.66796875, 1.328125, 0.33789063], [-1.8359375, 0.52734375, 0.6640625, 0.78125]])",
            "[3, 4]",
            "tensor([[[[-0.15039063, 0.49414063, 0.69140625, 0.50390625], [-0.56640625, 0.484375, -0.42382813, 0.515625]]]])",
            "tensor([[[[1.3828125, 1.0078125, -0.30078125, 0.98828125], [-0.84765625, 1.03125, -1.1328125, 0.96875]]]])",
        ]
    );
}

/// The builtin attention the grouped-query block calls built an f32 causal
/// mask. A caller's f32 causal mask gives what `forward` gives.
#[test]
fn grouped_query_attention_takes_half_tensors() {
    let program = "\
from nsl.nn.gqa import GroupedQueryAttention
let a = GroupedQueryAttention(8, 2, 1, 4, 0.0, 16, 10000.0, 2)
a.wq = (eye(8) * 0.5).to(DT)
a.wk = (ones([8, 4]) * 0.25).to(DT)
a.wv = (ones([8, 4]) * 0.125).to(DT)
a.wo = eye(8).to(DT)
let x = (arange(0, 24).reshape([1, 3, 8]) * 0.05).to(DT)
let dense = a.forward(x, false)
let masked = a.forward_masked(x, causal_mask(3).reshape([1, 3, 3]), false)
print(sum(abs(dense - masked)))
let seg = tensor([[1.0, 1.0, 1.0]])
let pos = tensor([[0.0, 1.0, 2.0]])
let packed = a.forward_packed(x, seg, pos, false)
print(sum(abs(dense - packed)).to(f32) < 0.1)
let (l, g) = grad(x):
    sum(a.forward(x, false))
print(g.shape)
";
    for dtype in ["fp16", "bf16"] {
        assert_eq!(
            run_nsl(&format!("gqa_{dtype}"), &program.replace("DT", dtype)),
            ["0.0", "1.0", "[1, 3, 8]"],
            "{dtype}"
        );
    }
}

/// A transformer block with half weights, trained with AdamW over two
/// micro-batches. The fused step that accumulation takes refused half
/// tensors; it has to give the decomposed ops' bits.
#[test]
fn a_half_transformer_trains_with_gradient_accumulation() {
    let program = "\
from nsl.nn.transformer import TransformerBlock
from nsl.nn.losses import cross_entropy

model Net:
    block: TransformerBlock = TransformerBlock(4, 2)

    fn forward(self, x: Tensor) -> Tensor:
        return self.block.forward(x).reshape([3, 4])

let m = Net()
m.block.attn.q_proj = (eye(4) * 0.5).to(DT)
m.block.attn.k_proj = (eye(4) * 0.25).to(DT)
m.block.attn.v_proj = eye(4).to(DT)
m.block.attn.out_proj = (eye(4) * 0.5).to(DT)
m.block.mlp.w1 = (arange(0, 64).reshape([16, 4]) * 0.01 - 0.3).to(DT)
m.block.mlp.b1 = m.block.mlp.b1.to(DT)
m.block.mlp.w2 = (arange(0, 64).reshape([4, 16]) * -0.005 + 0.15).to(DT)
m.block.mlp.b2 = m.block.mlp.b2.to(DT)
let x = tensor([[[1.0, 0.0, 2.0, -1.0], [0.0, 1.0, 1.0, 1.0], [-2.0, 0.5, 0.0, 1.0]]]).to(DT)
let t = tensor([1.0, 3.0, 0.0])

train(model = m, epochs = 4, grad_accumulation = 2):
    optimizer: AdamW(lr = 0.05, weight_decay = 0.1, eps = 0.001)
    step(batch):
        let loss = cross_entropy(m.forward(x), t)
    callbacks:
        on_step(step, loss):
            print(loss)

print(m.block.attn.q_proj)
print(m.block.mlp.b2)
print(m.block.norm1.weight)
";
    for dtype in ["fp16", "bf16"] {
        let src = program.replace("DT", dtype);
        let fused = run_nsl(&format!("accum_{dtype}"), &src);
        let decomposed = run_nsl_with(
            &format!("accum_ops_{dtype}"),
            &src,
            &[],
            &[("NSL_FASE_FUSED_STEP", "0")],
        );
        assert_eq!(fused, decomposed, "{dtype}");
        let first: f64 = fused[0].parse().expect("a loss");
        let last: f64 = fused[3].parse().expect("a loss");
        assert!(last < first, "{dtype}: the loss went from {first} to {last}");
    }
}

/// Under `--source-ad` the cross entropy is lowered from the graph, and the
/// builtin attention has its own backward, which read any dtype but f32 as
/// f64.
#[test]
fn source_ad_takes_half_logits_and_builtin_attention() {
    let program = "\
from nsl.nn.losses import cross_entropy
let x = tensor([[-4.0, -4.0, -1.5], [1.5, -1.0, 0.5], [-0.5, -0.5, 1.0], [4.0, -4.0, 4.0]]).to(DT)
let t = tensor([0.0, 2.0, -100.0, 1.0])
let (l, g) = grad(x):
    cross_entropy(x, t)
print(l)
print(g.shape)
let k = eye(2).reshape([1, 1, 2, 2]).to(DT)
let w = (eye(2) * 2.0).to(DT)
let (a, h) = grad(w):
    let q = k @ w
    sum(scaled_dot_product_attention(q, k, k, 0.5, true))
print(a)
print(h)
";
    for (dtype, loss) in [("fp16", "4.2382813"), ("bf16", "4.25")] {
        let src = program.replace("DT", dtype);
        let out = run_nsl_with(&format!("sad_{dtype}"), &src, &["--source-ad"], &[]);
        let tape = run_nsl(&format!("sad_tape_{dtype}"), &src);
        assert_eq!(out[0], loss, "{dtype}");
        assert_eq!(out, tape, "{dtype}");
    }
}

/// The rotary tables are f32. `rope` refused an f64 input, so
/// `RotaryEmbedding.forward` and every grouped-query block stopped with a
/// mixed-dtype error. The expected values are PyTorch's with f32 tables cast
/// to f64, to the f32 rounding of one table entry.
#[test]
fn rotary_positions_and_grouped_query_attention_take_double_tensors() {
    let program = "\
from nsl.nn.gqa import GroupedQueryAttention
from nsl.nn.rope import RotaryEmbedding
let r = RotaryEmbedding(4, 8, 10000.0)
let v = (ones([1, 1, 2, 4]) * 0.5).to(f64)
let (m, h) = grad(v):
    sum(r.forward(v, 2))
let out = r.forward(v, 2)
let want = tensor([0.5, 0.5, 0.5, 0.5, -0.1505843, 0.4949751, 0.6908866, 0.5049749]).reshape([1, 1, 2, 4])
let want_grad = tensor([1.0, 1.0, 1.0, 1.0, 1.3817733, 1.0099498, -0.3011686, 0.9899502]).reshape([1, 1, 2, 4])
print(sum(abs(out - want.to(f64))).to(f32) < 0.000001)
print(sum(abs(h - want_grad.to(f64))).to(f32) < 0.000001)
let a = GroupedQueryAttention(8, 2, 1, 4, 0.0, 16, 10000.0, 2)
a.wq = eye(8) * 0.5
a.wk = ones([8, 4]) * 0.25
a.wv = ones([8, 4]) * 0.125
a.wo = eye(8)
let x = arange(0, 24).reshape([1, 3, 8]) * 0.05
let (l, g) = grad(x):
    sum(a.forward(x, false))
let single = a.forward(x, false)
a.wq = a.wq.to(f64)
a.wk = a.wk.to(f64)
a.wv = a.wv.to(f64)
a.wo = a.wo.to(f64)
let y = x.to(f64)
let (l2, g2) = grad(y):
    sum(a.forward(y, false))
let double = a.forward(y, false)
print(sum(abs(double - single.to(f64))).to(f32) < 0.00001)
print(sum(abs(g2 - g.to(f64))).to(f32) < 0.00001)
let dense = a.forward_masked(y, causal_mask(3).reshape([1, 3, 3]), false)
print(sum(abs(double - dense)).to(f32) < 0.000001)
let packed = a.forward_packed(y, tensor([[1.0, 1.0, 1.0]]), tensor([[0.0, 1.0, 2.0]]), false)
print(sum(abs(double - packed)).to(f32) < 0.001)
";
    for flags in [&[] as &[&str], &["--source-ad"]] {
        let out = run_nsl_with(&format!("rope_f64_{}", flags.len()), program, flags, &[]);
        assert_eq!(out, ["1.0"; 6], "{flags:?}");
    }
}
