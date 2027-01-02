# NSL-Coder-RL (v3) — Compiler-in-the-Loop SFT, RFT & GRPO

End-to-end reinforcement learning pipeline that trains a code model to write **correct, executable NSL programs** using the real `nsl` compiler (`nsl check` + `nsl run`) as a verifiable reward oracle.

## Architecture & Unified Tokenizer v3

`NSLCoderRL` (`model.nsl`) is a fast **25.17M-parameter** deep-narrow QK-Norm GQA decoder (`8L / 384 / 6:2 GQA / hd=64 / d_ff=1024 / S=2048`) sharing the **exact same Tokenizer v3** (`models/tokenizers/nsl_code_v3_v32768.json`, `VOCAB_SIZE = 32,768`, 16 contiguous specials `32752..32767`) as `coder50m`..`coder7b`.

## Pipeline Components

1. **`tasks.json`** — **50 executable NSL coding tasks** across 5 progressive tiers (scalar/control-flow, tensor manipulation, linear algebra/activations, neural network `model` layers, and losses/autodiff), each carrying a prompt, runtime assertion `test_harness`, and verified `reference_solution`.
2. **`reward_runner.py`** — Sandboxed subprocess verifier running `nsl check` + `nsl run` with strict timeout and anti-reward-hacking scoring:
   - `0.00` — empty or syntax/parse error
   - `0.10` — parses cleanly, fails type/shape checking
   - `0.25` — passes `nsl check` cleanly (strict `< 0.30` cap unless runtime tests execute & pass!)
   - `0.30` — runs without crashing, fails assertions or times out
   - `1.00` — passes `nsl check` **and** passes every runtime assertion in `test_harness`
3. **`train_sft.nsl`** — Phase 1 packed GPU SFT warm-start (`packing=true, pack_separator=32752`, `no_decay=["vector"]`, `warmup_stable_decay`).
4. **`train_grpo.nsl`** — Phase 3 clipped GRPO policy-gradient update using `nsl.nn.losses.token_log_probs`, PPO-style ratio clipping (`ε = 0.2`), and Schulman unbiased KL regularization (`β = 0.04`) against a frozen reference policy.
5. **`grpo_driver.py`** — Orchestrator for Rejection Sampling (RFT) and GRPO rounds: generates group completions, scores them via `reward_runner.py`, computes group-relative advantages $A_i = (r_i - \bar r) / (\sigma_r + \epsilon)$, writes binary rollout tensors, and invokes `nsl run --source-ad train_grpo.nsl`.
6. **`test_coder_rl.py`** — Automated test suite verifying all 50 reference solutions pass against the live `nsl` binary and that reward-hacking candidates are strictly capped `<= 0.30`.

## Quick Start

```bash
# Verify all 50 tasks' reference solutions against the live `nsl` compiler
python3 models/coder-rl/reward_runner.py --check-references --nsl target/debug/nsl

# Run the coder-rl harness unit + live compiler test suite
python3 -m unittest models/coder-rl/test_coder_rl.py -v

# Phase 1 SFT warm-start (from models/coder-rl/; writes checkpoints/sft_state.nslm & checkpoints/sft_final.nslm)
nsl run --source-ad train_sft.nsl

# Phase 2/3 GRPO dry-run or live RL rounds
# Automatically seeds checkpoints/policy_in.nslm and checkpoints/ref_policy.nslm from
# checkpoints/sft_final.nslm -> checkpoints/sft_state.nslm when absent (or pass --init-checkpoint).
python3 models/coder-rl/grpo_driver.py --nsl target/debug/nsl --rounds 3
# python3 models/coder-rl/grpo_driver.py --nsl target/debug/nsl --rounds 3 --init-checkpoint models/coder-rl/checkpoints/sft_final.nslm
```
