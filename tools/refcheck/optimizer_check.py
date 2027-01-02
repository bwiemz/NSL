#!/usr/bin/env python3
"""Compare NSL's optimizer stack with PyTorch's over a few real update steps.

Two measurements, both from the same weights and batches on each side:

* **update parity** — AdamW (including `no_decay`, `first_moment_dtype="bf16"`)
  or Muon (mixed Newton-Schulz + AdamW routing) with any of gradient
  accumulation, global-norm clipping, decoupled weight decay, document packing,
  quantized GEMM dtypes (`mxfp8`/`fp8`), and `warmup_cosine` or
  `warmup_stable_decay` (WSD) schedules, run for `--steps` optimizer steps;
  reported as the relative error of the total parameter update, per parameter.
* **applied learning rate** (`--applied-lr`) — SGD's update is linear in the
  per-micro-batch gradients, and over a dozen small steps the model barely
  moves, so `init - after = sum_k c_k * g_k(init)`. A least-squares fit against
  the reference gradients recovers `c_k`, the rate NSL actually applied to
  micro-batch `k`.

    tools/refcheck/optimizer_check.py --tokens corpus.bin --nsl target/release/nsl \\
        --accum 4 --clip 1.0 --wd 0.1 --no-decay vector --scheduler wsd \\
        --first-moment-dtype bf16 --packing -- --source-ad --checkpoint-blocks
    tools/refcheck/optimizer_check.py --tokens corpus.bin --nsl target/release/nsl \\
        --optimizer muon --lr 0.02 --adamw-lr 3e-4 --wd 0.1 --no-decay vector \\
        -- --source-ad
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

from ref import (
    DEFAULT_EOS_ID,
    SIZES,
    VALID_ROLES,
    AdamWRef,
    Cfg,
    MuonRef,
    RefModel,
    Spread,
    autocast,
    batch_from_stream,
    bf16_criterion,
    build_train_program,
    eval_schedule,
    format_no_decay,
    grad_of,
    packed_batch_from_stream,
    read_nslm,
    relative_errors,
    run_nsl,
    write_model,
)

WARMUP, TOTAL, DECAY, MIN_LR = 8.0, 100.0, 20.0, 1e-5


def fit_params_for(cfg: Cfg) -> list[str]:
    mid = min(3, cfg.n_layers - 1)
    top = cfg.n_layers - 1
    return [f"blocks[{mid}].ffn.w_up", f"blocks[{top}].attn.wo", "blocks[0].ffn.w_down"]


def resolve_scheduler_kind(a: argparse.Namespace) -> str:
    if a.scheduler != "none":
        return a.scheduler
    if a.schedule or a.applied_lr:
        return "cosine"
    return "none"


def schedule_step(a: argparse.Namespace, k: int) -> int:
    """The schedule step of the update that micro-batch `k`'s window ends in."""
    window = k // a.accum
    if a.schedule_unit == "optimizer_step":
        return window
    return window * a.accum + a.accum - 1


def nsl_scheduler_line(kind: str, a: argparse.Namespace) -> str:
    if kind == "none":
        return ""
    if kind == "cosine":
        return (
            f"    scheduler: warmup_cosine(warmup_steps={WARMUP:g}, "
            f"total_steps={TOTAL:g}, min_lr={MIN_LR})\n"
        )
    if kind == "wsd":
        return (
            f"    scheduler: warmup_stable_decay(warmup_steps={WARMUP:g}, "
            f"total_steps={TOTAL:g}, decay_steps={a.decay_steps:g}, min_lr={MIN_LR})\n"
        )
    raise ValueError(f"unknown scheduler: {kind!r}")


def nsl_optimizer_expr(a: argparse.Namespace) -> str:
    nd = format_no_decay(a.no_decay)
    if a.optimizer == "adamw":
        fmd = (
            f', first_moment_dtype="{a.first_moment_dtype}"'
            if a.first_moment_dtype != "f32"
            else ""
        )
        return (
            f"AdamW(lr={a.lr}, weight_decay={a.wd}, beta1=0.9, beta2=0.95, "
            f"eps=1e-8{nd}{fmd})"
        )
    if a.optimizer == "muon":
        adamw_lr_arg = f", adamw_lr={a.adamw_lr}" if a.adamw_lr is not None else ""
        nesterov_lit = "false" if a.no_nesterov else "true"
        return (
            f"Muon(lr={a.lr}{adamw_lr_arg}, momentum={a.momentum}, "
            f"nesterov={nesterov_lit}, ns_steps={a.ns_steps}, "
            f"weight_decay={a.wd}, beta1=0.9, beta2=0.95, eps=1e-8{nd})"
        )
    raise ValueError(f"unknown optimizer: {a.optimizer!r}")


def nsl_run(a: argparse.Namespace, cfg: Cfg, seq: int, optimizer: str, micro: int) -> None:
    sched_kind = resolve_scheduler_kind(a)
    unit = (
        f', schedule_unit="{a.schedule_unit}"'
        if a.accum > 1 and sched_kind != "none" and a.schedule_unit != "legacy"
        else ""
    )
    train_args = (
        (f", grad_accumulation={a.accum}" if a.accum > 1 else "")
        + unit
        + (f", grad_clip={a.clip}" if a.clip > 0 else "")
        + (', precision="bf16"' if a.precision == "bf16" else "")
        + (f', param_dtype="{a.param_dtype}"' if a.param_dtype != "f32" else "")
        + (f', gemm_dtype="{a.gemm_dtype}"' if a.gemm_dtype else "")
    )
    program = build_train_program(
        cfg,
        batch=1,
        seq=seq,
        optimizer=optimizer,
        scheduler=nsl_scheduler_line(sched_kind, a),
        train_args=train_args,
        packing=a.packing,
        pack_separator=a.pack_separator,
    )
    run_nsl(a.nsl, a.workdir, program, a.nsl_flags)


def applied_lr_ok(
    got_lrs: list[float],
    expected_lrs: list[float],
    base_lr: float,
    residual: float,
    tol: float = 0.02,
) -> tuple[bool, float]:
    """Check recovered per-micro-batch learning rates, rejecting any NaN/Inf.

    Python's `max(0.0, nan)` returns `0.0`, which would silently accept all-NaN
    recovered rates without explicit finiteness checks.
    """
    if (
        not got_lrs
        or len(got_lrs) != len(expected_lrs)
        or not math.isfinite(base_lr)
        or base_lr <= 0.0
        or not math.isfinite(residual)
    ):
        return False, float("nan")
    diffs: list[float] = []
    for got, want in zip(got_lrs, expected_lrs):
        if not (math.isfinite(got) and math.isfinite(want)):
            return False, float("nan")
        diffs.append(abs(got - want) / base_lr)
    worst = max(diffs)
    return math.isfinite(worst) and worst < tol, worst


def applied_lr(
    a: argparse.Namespace, cfg: Cfg, seq: int, tokens: np.ndarray, micro: int
) -> int:
    sched_kind = resolve_scheduler_kind(a)
    nsl_run(a, cfg, seq, f"SGD(lr={a.lr})", micro)
    init, after = (
        read_nslm(a.workdir / "init.nslm"),
        read_nslm(a.workdir / "after.nslm"),
    )
    fit_params = fit_params_for(cfg)
    model = RefModel(cfg, init)
    grads = []
    for k in range(micro):
        model.zero_grad(set_to_none=True)
        if a.packing:
            ids, labels, seg_ids, pos_ids = packed_batch_from_stream(
                tokens, k, 1, seq, eos_id=a.pack_separator
            )
            loss = model.loss(ids, labels, segment_ids=seg_ids, position_ids=pos_ids)
        else:
            loss = model.loss(*batch_from_stream(tokens, k, 1, seq))
        loss.backward()
        named = model.named()
        grads.append(np.concatenate([grad_of(named[n]).ravel() for n in fit_params]))
    delta = np.concatenate(
        [
            (init[n].astype(np.float64) - after[n].astype(np.float64)).ravel()
            for n in fit_params
        ]
    )
    basis = np.stack(grads, axis=1)
    coeffs, *_ = np.linalg.lstsq(basis, delta, rcond=None)
    delta_norm = float(np.linalg.norm(delta))
    residual = (
        float(np.linalg.norm(basis @ coeffs - delta) / delta_norm)
        if math.isfinite(delta_norm) and delta_norm > 0.0
        else float("nan")
    )
    expected = [
        eval_schedule(
            sched_kind, a.lr, schedule_step(a, k), WARMUP, TOTAL, a.decay_steps, MIN_LR
        )
        for k in range(micro)
    ]
    got_lrs = [float(x) for x in (coeffs * a.accum)]
    print(f"{'micro':>5s} {'applied lr':>12s} {'schedule':>12s}")
    for k, (got, want) in enumerate(zip(got_lrs, expected)):
        print(f"{k:5d} {got:12.4e} {want:12.4e}")
    ok, worst = applied_lr_ok(got_lrs, expected, a.lr, residual, tol=0.02)
    print(
        f"{'ok' if ok else 'FAIL'}: largest |applied - schedule| is {worst:.1%} of the base rate (fit residual {residual:.1e})"
    )
    return 0 if ok else 1


def update_parity(
    a: argparse.Namespace, cfg: Cfg, seq: int, tokens: np.ndarray, micro: int
) -> int:
    nsl_run(a, cfg, seq, nsl_optimizer_expr(a), micro)
    init, after = (
        read_nslm(a.workdir / "init.nslm"),
        read_nslm(a.workdir / "after.nslm"),
    )
    d_ref = reference_update(a, cfg, seq, tokens, micro, init, None)
    d_nsl = {
        name: after[name].astype(np.float64) - init[name].astype(np.float64)
        for name in d_ref
    }
    rel_b = relative_errors(d_nsl, d_ref)
    rels = sorted(
        ((r, k) for k, r in rel_b.items()),
        key=lambda item: (math.isnan(item[0]), item[0]),
        reverse=True,
    )
    for rel, name in rels[:5]:
        print(f"{name:32s} update relative error {rel:.2e}")
    b = Spread.of(rel_b)
    if a.autocast:
        d_ac = reference_update(a, cfg, seq, tokens, micro, init, a.autocast)
        sa = Spread.of(relative_errors(d_ac, d_ref))
        sc = Spread.of(relative_errors(d_nsl, d_ac))
        for label, sp in (
            ("(a) autocast vs f32", sa),
            ("(b) NSL vs f32     ", b),
            ("(c) NSL vs autocast", sc),
        ):
            print(f"{label}  median {sp.median:.2e}  worst {sp.worst:.2e}")
        ok, line = bf16_criterion([b], [sa])
        print(line)
        return 0 if ok else 1
    ok = math.isfinite(b.median) and math.isfinite(b.worst) and b.worst <= a.tol
    print(
        f"{'ok' if ok else 'FAIL'}: median {b.median:.2e}, worst {b.worst:.2e} over {len(rels)} parameters (tolerance {a.tol:.0e})"
    )
    return 0 if ok else 1


def reference_update(
    a: argparse.Namespace,
    cfg: Cfg,
    seq: int,
    tokens: np.ndarray,
    micro: int,
    init: dict[str, np.ndarray],
    mode: str | None,
) -> dict[str, np.ndarray]:
    """The twin's total update per parameter (f64) from `init`."""
    sched_kind = resolve_scheduler_kind(a)
    model = RefModel(cfg, init)
    model.train()
    named = model.named()
    params = list(named.values())
    if a.optimizer == "adamw":
        opt: AdamWRef | MuonRef = AdamWRef(
            named,
            lr=a.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=a.wd,
            no_decay=a.no_decay,
            first_moment_dtype=a.first_moment_dtype,
        )
    else:
        opt = MuonRef(
            named,
            lr=a.lr,
            adamw_lr=a.adamw_lr,
            momentum=a.momentum,
            nesterov=not a.no_nesterov,
            ns_steps=a.ns_steps,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            weight_decay=a.wd,
            no_decay=a.no_decay,
        )
    for k in range(micro):
        with autocast(mode):
            if a.packing:
                ids, labels, seg_ids, pos_ids = packed_batch_from_stream(
                    tokens, k, 1, seq, eos_id=a.pack_separator
                )
                loss = (
                    model.loss(ids, labels, segment_ids=seg_ids, position_ids=pos_ids)
                    / a.accum
                )
            else:
                loss = model.loss(*batch_from_stream(tokens, k, 1, seq)) / a.accum
        loss.backward()
        if (k + 1) % a.accum == 0:
            step_lr = (
                eval_schedule(
                    sched_kind,
                    a.lr,
                    schedule_step(a, k),
                    WARMUP,
                    TOTAL,
                    a.decay_steps,
                    MIN_LR,
                )
                if sched_kind != "none"
                else a.lr
            )
            if a.clip > 0:
                torch.nn.utils.clip_grad_norm_(params, a.clip)
            opt.step(lr=step_lr)
            opt.zero_grad()
    out = {
        name: p.detach().cpu().numpy().astype(np.float64)
        - init[name].astype(np.float64)
        for name, p in model.named().items()
    }
    del model, opt
    torch.cuda.empty_cache()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--size", choices=sorted(SIZES), default="50m")
    ap.add_argument("--tokens", required=True, type=Path)
    ap.add_argument("--nsl", default="nsl")
    ap.add_argument("--workdir", type=Path, default=Path("refcheck-work/optim"))
    ap.add_argument("--steps", type=int, default=3, help="optimizer steps")
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--seq", type=int, help="defaults to the model's max_seq_len")
    ap.add_argument(
        "--optimizer",
        choices=["adamw", "muon"],
        default="adamw",
        help="optimizer to compare (default: adamw)",
    )
    ap.add_argument(
        "--schedule-unit",
        choices=["optimizer_step", "micro_batch", "legacy"],
        default="optimizer_step",
        help="what one schedule step is under --accum",
    )
    ap.add_argument(
        "--scheduler",
        choices=["none", "cosine", "wsd"],
        default="none",
        help="LR schedule: cosine (warmup_cosine) or wsd (warmup_stable_decay)",
    )
    ap.add_argument("--decay-steps", type=float, default=DECAY, help="WSD cooldown steps")
    ap.add_argument("--clip", type=float, default=0.0)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument(
        "--no-decay",
        action="append",
        choices=list(VALID_ROLES),
        default=[],
        help="exempt parameter role from weight decay (repeatable, e.g. --no-decay vector)",
    )
    ap.add_argument(
        "--first-moment-dtype",
        choices=["f32", "bf16"],
        default="f32",
        help="AdamW first moment storage dtype (default: f32)",
    )
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--adamw-lr", type=float, default=None, help="Muon AdamW-arm LR")
    ap.add_argument("--momentum", type=float, default=0.95, help="Muon momentum")
    ap.add_argument("--ns-steps", type=int, default=5, help="Muon Newton-Schulz steps")
    ap.add_argument("--no-nesterov", action="store_true", help="disable Nesterov in Muon")
    ap.add_argument(
        "--schedule", action="store_true", help="shorthand for --scheduler cosine"
    )
    ap.add_argument(
        "--applied-lr",
        action="store_true",
        help="recover the rate applied per micro-batch",
    )
    ap.add_argument("--tol", type=float, default=3e-2)
    ap.add_argument(
        "--precision",
        choices=["f32", "bf16"],
        default="f32",
        help="the NSL train header's precision= (bf16: activation storage)",
    )
    ap.add_argument(
        "--param-dtype",
        choices=["f32", "bf16-split", "bf16-master", "bf16-sr"],
        default="f32",
        help="the NSL train header's param_dtype= (needs --precision bf16)",
    )
    ap.add_argument(
        "--gemm-dtype",
        choices=["bf16", "fp8", "mxfp8"],
        default=None,
        help="optional NSL train header gemm_dtype= (requires --precision bf16)",
    )
    ap.add_argument(
        "--packing",
        action="store_true",
        help="use packed DataLoader + forward_train_packed (segment_ids + position_ids)",
    )
    ap.add_argument(
        "--pack-separator",
        type=int,
        default=DEFAULT_EOS_ID,
        help=f"document separator token ID for --packing (default: {DEFAULT_EOS_ID})",
    )
    ap.add_argument(
        "--autocast",
        choices=["bf16"],
        help="also run the twin under torch.autocast and apply the bf16 criterion",
    )
    ap.add_argument("nsl_flags", nargs="*", default=["--source-ad"])
    a = ap.parse_args()
    if a.applied_lr and (a.clip > 0 or a.wd > 0):
        raise SystemExit("--applied-lr fits a plain SGD update; drop --clip/--wd")

    cfg = write_model(a.size, a.workdir)
    seq = a.seq or cfg.max_seq
    micro = a.steps * a.accum
    tokens = np.fromfile(a.tokens, dtype=np.uint16)[: micro * seq]
    if len(tokens) < micro * seq:
        raise SystemExit(f"{a.tokens}: need {micro * seq} tokens, found {len(tokens)}")
    tokens.tofile(a.workdir / "tokens.bin")
    return (
        applied_lr(a, cfg, seq, tokens, micro)
        if a.applied_lr
        else update_parity(a, cfg, seq, tokens, micro)
    )


if __name__ == "__main__":
    sys.exit(main())
