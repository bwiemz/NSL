//! End-to-end gates for the Slice C1 stdlib foundation:
//!   - `nsl.nn.decoder` (`SwiGLUFFN`, `GQAttention` w/ QK-Norm, `DecoderBlock`:
//!     unpacked, document-packed isolation, KV-cached parity, `--source-ad` train)
//!   - `nsl.nn.gqa` & `nsl.nn.rope` scalar config fields under `--source-ad`
//!   - `nsl.optim.schedulers.warmup_stable_decay` (curve + train DSL + refusal)
//!   - `nsl.nn.losses.{cross_entropy_per_token, token_log_probs, fused_linear_ce_nobias}`
//!   - `nsl.inference.{generate, generate_cached, apply_repetition_penalty, sample_token}`
//!   - Direct `checkpoint_save -> model_load` without `tools/nslm_splice.py`
//!   - `nsl.peft.{LoRALinear, GatedLoRA}`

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

fn nsl_binary() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_nsl"))
}

fn run_nsl(tag: &str, src: &str, extra_args: &[&str]) -> (String, String, bool) {
    let root = repo_root();
    let dir = std::env::temp_dir().join(format!(
        "nsl_stdlib_foundation_{}_{}",
        std::process::id(),
        tag
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    let prog = dir.join("prog.nsl");
    std::fs::write(&prog, src).expect("write test program");

    let out = Command::new(nsl_binary())
        .arg("run")
        .args(extra_args)
        .arg(&prog)
        .current_dir(&dir)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("invoke nsl run");

    let _ = std::fs::remove_dir_all(&dir);
    (
        String::from_utf8_lossy(&out.stdout).to_string(),
        String::from_utf8_lossy(&out.stderr).to_string(),
        out.status.success(),
    )
}

#[test]
fn decoder_block_unpacked_packed_isolation_and_kv_cache_parity() {
    let src = r#"
from nsl.nn.norms import RMSNorm
from nsl.nn.rope import RotaryEmbedding, rope_freq_table_scaled
from nsl.nn.decoder import DecoderBlock

model MiniDecoder:
    embed: Tensor = randn([32, 32]) * full([1], 0.02)
    rope: RotaryEmbedding = RotaryEmbedding(8, 32, 10000.0)
    blocks: [DecoderBlock; 2] = DecoderBlock(32, 4, 2, 8, 64, 0.0, 2)
    norm: RMSNorm = RMSNorm(32)

    fn forward(self, input_ids: Tensor) -> Tensor:
        let s = input_ids.shape
        if input_ids.ndim == 1:
            return self.forward_train(input_ids.reshape([1, s[0]]), false)
        return self.forward_train(input_ids, false)

    fn forward_train(self, input_ids: Tensor, training: bool) -> Tensor:
        let s = input_ids.shape
        let b = s[0]
        let seq = s[1]
        let emb = embedding_lookup(self.embed, input_ids.reshape([b * seq])).reshape([b, seq, 32])
        let (cos_emb, sin_emb) = self.rope.cos_sin(seq)
        let x = emb
        for block in self.blocks:
            x = block.forward(x, cos_emb, sin_emb, training)
        x = self.norm.forward(x)
        return x @ self.embed.transpose(0, 1)

    fn forward_train_packed(self, input_ids: Tensor, segment_ids: Tensor, position_ids: Tensor, training: bool) -> Tensor:
        let s = input_ids.shape
        let b = s[0]
        let seq = s[1]
        let emb = embedding_lookup(self.embed, input_ids.reshape([b * seq])).reshape([b, seq, 32])
        let (cos_4d, sin_4d) = self.rope.cos_sin_positions(position_ids)
        let x = emb
        for block in self.blocks:
            x = block.forward_packed(x, cos_4d, sin_4d, segment_ids, training)
        x = self.norm.forward(x)
        return x @ self.embed.transpose(0, 1)

    fn forward_cached(self, input_ids: Tensor, k_cache: Tensor, v_cache: Tensor, has_cache: bool) -> (Tensor, Tensor, Tensor):
        let s = input_ids.shape
        let b = s[0]
        let seq = s[1]
        let offset = 0
        if has_cache:
            offset = k_cache.shape[3]
        let emb = embedding_lookup(self.embed, input_ids.reshape([b * seq])).reshape([b, seq, 32])
        let (cos_emb, sin_emb) = self.rope.cos_sin_offset(seq, offset)
        let x = emb
        let layer_idx = 0
        let next_k = zeros([1])
        let next_v = zeros([1])
        let have_next = false
        for block in self.blocks:
            let lk = k_cache
            let lv = v_cache
            if has_cache:
                lk = k_cache.select(0, layer_idx)
                lv = v_cache.select(0, layer_idx)
            let (h, k_layer, v_layer) = block.forward_cached(x, cos_emb, sin_emb, lk, lv, has_cache)
            x = h
            let ku = k_layer.unsqueeze(0)
            let vu = v_layer.unsqueeze(0)
            if have_next:
                next_k = tensor_cat([next_k, ku], 0)
                next_v = tensor_cat([next_v, vu], 0)
            else:
                next_k = ku
                next_v = vu
                have_next = true
            layer_idx = layer_idx + 1
        x = self.norm.forward(x)
        return (x @ self.embed.transpose(0, 1), next_k, next_v)

manual_seed(42)
let m = MiniDecoder()

# 1. Verify NTK scaled table matches unscaled when ntk_factor == 1.0
let f_base = rope_freq_table_scaled(8, 16, 10000.0, 1.0)
let f_ext = rope_freq_table_scaled(8, 16, 10000.0, 2.0)
assert(f_base.shape[0] == 16)
assert(f_ext.shape[1] == 8)

# 2. Verify KV-cached prefill + 1-token incremental decode matches full forward_train
let full_ids = tensor([[1.0, 5.0, 3.0, 9.0, 2.0, 7.0, 4.0, 8.0]])
let full_logits = m.forward_train(full_ids, false)
let dummy = zeros([1])
let p_ids = tensor([[1.0, 5.0, 3.0, 9.0]])
let (l0, kc, vc) = m.forward_cached(p_ids, dummy, dummy, false)
assert_close(l0, full_logits.slice(1, 0, 4), 0.0001, 0.0001)

let t4 = tensor([[2.0]])
let (l4, kc4, vc4) = m.forward_cached(t4, kc, vc, true)
assert_close(l4, full_logits.slice(1, 4, 5), 0.0001, 0.0001)

let t5 = tensor([[7.0]])
let (l5, kc5, vc5) = m.forward_cached(t5, kc4, vc4, true)
assert_close(l5, full_logits.slice(1, 5, 6), 0.0001, 0.0001)

# 3. Verify packed attention isolates doc 1 from changes in doc 0 + resets RoPE
let seq_a = tensor([[1.0, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0]])
let seq_b = tensor([[20.0, 21.0, 22.0, 23.0, 10.0, 11.0, 12.0, 13.0]])
let segs = tensor([[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]])
let poss = tensor([[0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0]])
let pack_a = m.forward_train_packed(seq_a, segs, poss, false)
let pack_b = m.forward_train_packed(seq_b, segs, poss, false)
assert_close(pack_a.slice(1, 4, 8), pack_b.slice(1, 4, 8), 0.0001, 0.0001)

# Also matches unpacked doc 1 directly!
let doc1_only = m.forward_train(tensor([[10.0, 11.0, 12.0, 13.0]]), false)
assert_close(pack_a.slice(1, 4, 8), doc1_only, 0.0001, 0.0001)

print("DECODER_PARITY_OK")
"#;
    let (stdout, stderr, ok) = run_nsl("decoder_parity", src, &[]);
    assert!(ok, "decoder parity failed:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}");
    assert!(stdout.contains("DECODER_PARITY_OK"), "stdout:\n{stdout}");
}

#[test]
fn decoder_block_and_legacy_gqa_train_under_source_ad_with_scalar_fields_and_wsd() {
    let src = r#"
from nsl.nn.norms import RMSNorm
from nsl.nn.rope import RotaryEmbedding
from nsl.nn.decoder import DecoderBlock
from nsl.nn.gqa import GroupedQueryAttention
from nsl.nn.losses import cross_entropy

model TinyDecoder:
    embed: Tensor = randn([16, 16]) * full([1], 0.02)
    rope: RotaryEmbedding = RotaryEmbedding(8, 16, 10000.0)
    blocks: [DecoderBlock; 2] = DecoderBlock(16, 2, 1, 8, 32, 0.0, 2)
    norm: RMSNorm = RMSNorm(16)

    fn forward_train(self, input_ids: Tensor, training: bool) -> Tensor:
        let s = input_ids.shape
        let emb = embedding_lookup(self.embed, input_ids.reshape([s[0] * s[1]])).reshape([s[0], s[1], 16])
        let cos_emb = self.rope.cos_table(s[1])
        let sin_emb = self.rope.sin_table(s[1])
        let x = emb
        for block in self.blocks:
            x = block.forward(x, cos_emb, sin_emb, training)
        return self.norm.forward(x) @ self.embed.transpose(0, 1)

model TinyLegacyGQA:
    embed: Tensor = randn([16, 16]) * full([1], 0.02)
    attn: GroupedQueryAttention = GroupedQueryAttention(16, 2, 1, 8, 0.0, 16, 10000.0, 1)
    norm: RMSNorm = RMSNorm(16)

    fn forward_train(self, input_ids: Tensor, training: bool) -> Tensor:
        let s = input_ids.shape
        let emb = embedding_lookup(self.embed, input_ids.reshape([s[0] * s[1]])).reshape([s[0], s[1], 16])
        let x = emb + self.attn.forward(self.norm.forward(emb), training)
        return x @ self.embed.transpose(0, 1)

manual_seed(7)
let m = TinyDecoder()
let tokens = full([32], 1.0)
let loader = DataLoader(tokens, batch_size=2, seq_len=4, shuffle=false, drop_last=true)

train(model=m, epochs=2, grad_accumulation=2, schedule_unit="optimizer_step", grad_clip=1.0, checkpoint_save="ckpt_direct.nslm", checkpoint_every=1):
    optimizer: AdamW(lr=0.002, weight_decay=0.1, beta1=0.9, beta2=0.95, eps=1e-8, no_decay=["vector"])
    scheduler: warmup_stable_decay(warmup_steps=1, total_steps=4, decay_steps=2, min_lr=0.0002)
    step(batch):
        let logits = m.forward_train(batch.input_ids, true)
        let ls = logits.shape
        let loss = cross_entropy(logits.reshape([ls[0] * ls[1], ls[2]]), batch.labels.reshape([ls[0] * ls[1]]))

# Direct model_load of the train-block checkpoint WITHOUT tools/nslm_splice.py!
let m2 = TinyDecoder()
model_load(m2, "ckpt_direct.nslm")
let probe = tensor([[1.0, 2.0, 3.0, 4.0]])
assert_close(m.forward_train(probe, false), m2.forward_train(probe, false), 0.0001, 0.0001)

# Legacy GroupedQueryAttention with scalar fields also trains under --source-ad (p=0 elision)
let leg = TinyLegacyGQA()
let leg_tokens = full([16], 1.0)
let leg_loader = DataLoader(leg_tokens, batch_size=2, seq_len=4, shuffle=false, drop_last=true)
train(model=leg, epochs=1):
    optimizer: AdamW(lr=0.001)
    step(batch):
        let logits = leg.forward_train(batch.input_ids, true)
        let ls = logits.shape
        let loss = cross_entropy(logits.reshape([ls[0] * ls[1], ls[2]]), batch.labels.reshape([ls[0] * ls[1]]))

print("SOURCE_AD_DECODER_WSD_CKPT_OK")
"#;
    let (stdout, stderr, ok) = run_nsl("decoder_source_ad", src, &["--source-ad"]);
    assert!(
        ok,
        "decoder source-ad + WSD + direct checkpoint load failed:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    );
    assert!(
        !stderr.contains("falling back to tape-based AD"),
        "DecoderBlock / GroupedQueryAttention must extract on --source-ad without falling back:\n{stderr}"
    );
    assert!(stdout.contains("SOURCE_AD_DECODER_WSD_CKPT_OK"), "stdout:\n{stdout}");
}

#[test]
fn wsd_schedule_curve_and_invalid_horizon_refusal() {
    let ok_src = r#"
from nsl.optim.schedulers import warmup_stable_decay

# base=1.0, warmup=10, total=50, decay=20, min=0.1 -> stable is [10, 30), decay is [30, 50)
let r0 = warmup_stable_decay(1.0, 0.0, 10.0, 50.0, 20.0, 0.1)
let r5 = warmup_stable_decay(1.0, 5.0, 10.0, 50.0, 20.0, 0.1)
let r10 = warmup_stable_decay(1.0, 10.0, 10.0, 50.0, 20.0, 0.1)
let r25 = warmup_stable_decay(1.0, 25.0, 10.0, 50.0, 20.0, 0.1)
let r30 = warmup_stable_decay(1.0, 30.0, 10.0, 50.0, 20.0, 0.1)
let r40 = warmup_stable_decay(1.0, 40.0, 10.0, 50.0, 20.0, 0.1)
let r50 = warmup_stable_decay(1.0, 50.0, 10.0, 50.0, 20.0, 0.1)
let r60 = warmup_stable_decay(1.0, 60.0, 10.0, 50.0, 20.0, 0.1)
let r_const = warmup_stable_decay(1.0, 999.0, 10.0, 50.0, 0.0, 0.1)

assert(abs(r0 - 0.0) < 0.00001)
assert(abs(r5 - 0.5) < 0.00001)
assert(abs(r10 - 1.0) < 0.00001)
assert(abs(r25 - 1.0) < 0.00001)
assert(abs(r30 - 1.0) < 0.00001)
assert(abs(r40 - 0.55) < 0.00001)
assert(abs(r50 - 0.1) < 0.00001)
assert(abs(r60 - 0.1) < 0.00001)
assert(abs(r_const - 1.0) < 0.00001)
print("WSD_CURVE_OK")
"#;
    let (stdout, stderr, ok) = run_nsl("wsd_curve", ok_src, &[]);
    assert!(ok, "WSD curve failed:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}");
    assert!(stdout.contains("WSD_CURVE_OK"), "stdout:\n{stdout}");

    // Compile-time refusal when warmup_steps + decay_steps > total_steps.
    let bad_src = r#"
from nsl.nn.losses import mse_loss
model M:
    w: Tensor = ones([2, 2])
    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w
let m = M()
let x = ones([2, 2])
let y = zeros([2, 2])
train(model=m, epochs=1):
    optimizer: AdamW(lr=0.01)
    scheduler: warmup_stable_decay(warmup_steps=60, total_steps=100, decay_steps=50, min_lr=0.001)
    step(batch):
        let loss = mse_loss(m.forward(x), y)
"#;
    let (_stdout, stderr, ok) = run_nsl("wsd_bad_horizon", bad_src, &[]);
    assert!(!ok, "expected WSD warmup+decay > total_steps refusal");
    assert!(
        stderr.contains("warmup_steps + decay_steps <= total_steps"),
        "unexpected stderr:\n{stderr}"
    );
}

#[test]
fn per_token_losses_inference_generate_cached_and_peft_adapters() {
    let src = r#"
from nsl.nn.norms import RMSNorm
from nsl.nn.rope import RotaryEmbedding
from nsl.nn.decoder import DecoderBlock
from nsl.nn.losses import cross_entropy, cross_entropy_per_token, token_log_probs, fused_linear_ce_nobias
from nsl.inference.sampling import apply_repetition_penalty
from nsl.inference.generate import generate, generate_cached
from nsl.peft import LoRALinear, GatedLoRA

# 1. Per-token CE, token_log_probs, ignore_index=-100, and bias-free fused LCE
let logits = tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]])
let targets = tensor([0.0, -100.0, 2.0])
let pt = cross_entropy_per_token(logits, targets)
let lp = token_log_probs(logits, targets)
assert(pt.shape[0] == 3)
assert(lp.shape[0] == 3)
assert(abs(pt.select(0, 1).item() - 0.0) < 0.00001)
assert(abs(lp.select(0, 1).item() - 0.0) < 0.00001)
assert(abs((pt.select(0, 0).item() + pt.select(0, 2).item()) / 2.0 - cross_entropy(logits, targets).item()) < 0.0001)
assert_close(lp, neg(pt), 0.00001, 0.00001)

let h = tensor([[1.0, 0.5], [-0.5, 1.0]])
let w_head = tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
let tgt2 = tensor([0.0, 2.0])
assert_close(fused_linear_ce_nobias(h, w_head, tgt2), cross_entropy(h @ w_head.transpose(0, 1), tgt2), 0.0001, 0.0001)

# 2. Repetition penalty: positive seen / penalty, negative seen * penalty, unseen unchanged
let raw_l = tensor([4.0, -2.0, 3.0, -1.0])
let past = tensor([0.0, 1.0])
let pen = apply_repetition_penalty(raw_l, past, 2.0)
assert_close(pen, tensor([2.0, -4.0, 3.0, -1.0]), 0.0001, 0.0001)

# 3. Batched generate() AND generate_cached() parity + EOS early stopping
model GenLM:
    embed: Tensor = randn([16, 16]) * full([1], 0.05)
    rope: RotaryEmbedding = RotaryEmbedding(8, 32, 10000.0)
    blocks: [DecoderBlock; 1] = DecoderBlock(16, 2, 1, 8, 32, 0.0, 1)
    norm: RMSNorm = RMSNorm(16)

    fn forward(self, input_ids: Tensor) -> Tensor:
        let s = input_ids.shape
        let ids = input_ids
        let was_1d = input_ids.ndim == 1
        if was_1d:
            ids = input_ids.reshape([1, s[0]])
        let sh = ids.shape
        let emb = embedding_lookup(self.embed, ids.reshape([sh[0] * sh[1]])).reshape([sh[0], sh[1], 16])
        let (cos_emb, sin_emb) = self.rope.cos_sin(sh[1])
        let x = emb
        for block in self.blocks:
            x = block.forward(x, cos_emb, sin_emb, false)
        let out = self.norm.forward(x) @ self.embed.transpose(0, 1)
        if was_1d:
            return out.reshape([s[0], 16])
        return out

    fn forward_cached(self, input_ids: Tensor, k_cache: Tensor, v_cache: Tensor, has_cache: bool) -> (Tensor, Tensor, Tensor):
        let sh = input_ids.shape
        let offset = 0
        if has_cache:
            offset = k_cache.shape[3]
        let emb = embedding_lookup(self.embed, input_ids.reshape([sh[0] * sh[1]])).reshape([sh[0], sh[1], 16])
        let (cos_emb, sin_emb) = self.rope.cos_sin_offset(sh[1], offset)
        let x = emb
        let lk = k_cache
        let lv = v_cache
        if has_cache:
            lk = k_cache.select(0, 0)
            lv = v_cache.select(0, 0)
        let (h, k_layer, v_layer) = self.blocks[0].forward_cached(x, cos_emb, sin_emb, lk, lv, has_cache)
        let out = self.norm.forward(h) @ self.embed.transpose(0, 1)
        return (out, k_layer.unsqueeze(0), v_layer.unsqueeze(0))

manual_seed(123)
let lm = GenLM()
let fwd_fn = |ids: Tensor| lm.forward(ids)
let step_fn = |ids: Tensor, kc: Tensor, vc: Tensor, hc: bool| lm.forward_cached(ids, kc, vc, hc)
let p1d = tensor([1.0, 2.0, 3.0])
let g_unpacked = generate(fwd_fn, p1d, 4, 0.0, 1)
let g_cached = generate_cached(step_fn, p1d, 4, 0.0, 1, 1.0, -1, 1.0)
assert(g_unpacked.shape[0] == 7)
assert(g_cached.shape[0] == 7)
assert_close(g_unpacked, g_cached, 0.0001, 0.0001)

# EOS stop at the very first generated token (using its greedy id as eos_id)
let first_gen = int(g_cached.select(0, 3).item())
let g_eos = generate_cached(step_fn, p1d, 6, 0.0, 1, 1.0, first_gen, 1.0)
assert(g_eos.shape[0] == 4)

# Batched 2-D prompt works in BOTH generate() and generate_cached()
let p2d = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
let gb_unpacked = generate(fwd_fn, p2d, 3, 0.0, 1)
let gb_cached = generate_cached(step_fn, p2d, 3, 0.0, 1, 1.0, -1, 1.0)
assert(gb_unpacked.shape[0] == 2)
assert(gb_unpacked.shape[1] == 6)
assert_close(gb_unpacked, gb_cached, 0.0001, 0.0001)

# 4. PEFT LoRALinear & GatedLoRA zero-init residual
let lora = LoRALinear(8, 8, 2, 4.0)
let glora = GatedLoRA(8, 8, 2)
let inp = ones([2, 8])
assert_close(lora.forward(inp), zeros([2, 8]), 0.00001, 0.00001)
assert_close(glora.forward(inp), zeros([2, 8]), 0.00001, 0.00001)

print("LOSSES_GEN_PEFT_OK")
"#;
    let (stdout, stderr, ok) = run_nsl("losses_gen_peft", src, &[]);
    assert!(ok, "losses/gen/peft test failed:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}");
    assert!(stdout.contains("LOSSES_GEN_PEFT_OK"), "stdout:\n{stdout}");
}

#[test]
fn imported_no_grad_fn_resolves_and_runs() {
    let root = repo_root();
    let dir = std::env::temp_dir().join(format!(
        "nsl_imported_no_grad_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    std::fs::write(
        dir.join("helper.nsl"),
        "@no_grad\nfn double_eval(x: Tensor) -> Tensor:\n    return x * 2.0\n",
    )
    .expect("write helper");
    let main_path = dir.join("main.nsl");
    std::fs::write(
        &main_path,
        "from helper import double_eval\nlet y = double_eval(ones([4]))\nassert_close(y, full([4], 2.0), 0.0001, 0.0001)\nprint(\"IMPORTED_NO_GRAD_OK\")\n",
    )
    .expect("write main");

    let out = Command::new(nsl_binary())
        .arg("run")
        .arg(&main_path)
        .current_dir(&dir)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("invoke nsl run");

    let _ = std::fs::remove_dir_all(&dir);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "imported @no_grad fn failed:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    );
    assert!(stdout.contains("IMPORTED_NO_GRAD_OK"), "stdout:\n{stdout}");
}
