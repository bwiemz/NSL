#!/usr/bin/env python3
"""A PyTorch training run that mirrors an NSL `train` block, for loss-curve comparison.

Same weights (an `.nslm` written by `model_save`), same batches in the same order
(`DataLoader(shuffle=false)` unpacked or packed with `segment_ids` + `position_ids`),
gradient accumulation as a mean over the window, global-norm clipping, AdamW
(with `no_decay` and `first_moment_dtype="bf16"`) or Muon (mixed Newton-Schulz +
AdamW routing), and `warmup_cosine` or `warmup_stable_decay` (WSD) evaluated in
`optimizer_step` or `micro_batch` units. Prints `micro <n> loss <x>` with `n`
1-based, the number NSL's `on_step(step, loss)` reports.

    tools/refcheck/train_ref.py --size 500m --init init.nslm --tokens train.bin --val val.bin \\
        --batch 2 --accum 8 --micro-steps 4096 --lr 3e-4 --scheduler wsd --warmup 200 \\
        --total 512 --decay-steps 100 --min-lr 3e-5 --schedule-unit optimizer_step \\
        --wd 0.1 --no-decay vector --first-moment-dtype bf16 --clip 1.0 --packing --autocast bf16
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from ref import (
    DEFAULT_EOS_ID,
    SIZES,
    VALID_ROLES,
    AdamWRef,
    MuonRef,
    RefModel,
    autocast,
    batch_from_stream,
    eval_schedule,
    packed_batch_from_stream,
    read_nslm,
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--size", choices=sorted(SIZES), default="50m")
    ap.add_argument("--init", required=True, type=Path)
    ap.add_argument("--tokens", required=True, type=Path)
    ap.add_argument("--val", type=Path)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--micro-steps", type=int, required=True)
    ap.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--adamw-lr", type=float, default=None, help="Muon AdamW-arm LR")
    ap.add_argument("--momentum", type=float, default=0.95, help="Muon momentum")
    ap.add_argument("--ns-steps", type=int, default=5, help="Muon Newton-Schulz steps")
    ap.add_argument("--no-nesterov", action="store_true", help="disable Nesterov in Muon")
    ap.add_argument(
        "--scheduler",
        choices=["none", "cosine", "wsd"],
        default="cosine",
        help="LR schedule when --total > 0 (default: cosine)",
    )
    ap.add_argument(
        "--schedule-unit",
        choices=["optimizer_step", "micro_batch"],
        default="optimizer_step",
        help="step index passed to the LR schedule (default: optimizer_step)",
    )
    ap.add_argument("--warmup", type=float, default=0.0)
    ap.add_argument("--total", type=float, default=0.0, help="0 = constant rate")
    ap.add_argument("--decay-steps", type=float, default=0.0, help="WSD cooldown steps")
    ap.add_argument("--min-lr", type=float, default=0.0)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument(
        "--no-decay",
        action="append",
        choices=list(VALID_ROLES),
        default=[],
        help="exempt parameter role from weight decay (e.g. --no-decay vector)",
    )
    ap.add_argument(
        "--first-moment-dtype",
        choices=["f32", "bf16"],
        default="f32",
        help="AdamW first-moment storage dtype (default: f32)",
    )
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--clip", type=float, default=0.0)
    ap.add_argument("--print-every", type=int, default=20)
    ap.add_argument(
        "--packing",
        action="store_true",
        help="mirror DataLoader(packing=true) with segment_ids + position_ids",
    )
    ap.add_argument(
        "--pack-separator",
        type=int,
        default=DEFAULT_EOS_ID,
        help=f"document separator token ID for --packing (default: {DEFAULT_EOS_ID})",
    )
    ap.add_argument(
        "--tf32",
        action="store_true",
        help="allow TF32 matmuls, NSL's default arithmetic",
    )
    ap.add_argument(
        "--autocast",
        choices=["bf16"],
        help='train under torch.autocast (the twin of NSL\'s precision="bf16"); '
        "the held-out loss stays f32, as NSL's eval outside the train block does",
    )
    ap.add_argument(
        "--gemm-dtype",
        choices=["bf16", "fp8", "mxfp8"],
        default="bf16",
        help="target NSL gemm_dtype being compared (recorded in run header)",
    )
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = a.tf32
    cfg = SIZES[a.size][1]
    seq = a.seq or cfg.max_seq
    tokens = np.fromfile(a.tokens, dtype=np.uint16)
    model = RefModel(cfg, read_nslm(a.init))
    model.train()
    named = model.named()
    params = list(named.values())
    if a.optimizer == "adamw":
        opt: AdamWRef | MuonRef = AdamWRef(
            named,
            lr=a.lr,
            betas=(a.beta1, a.beta2),
            eps=a.eps,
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
            beta1=a.beta1,
            beta2=a.beta2,
            eps=a.eps,
            weight_decay=a.wd,
            no_decay=a.no_decay,
        )
    print(
        f"ref_config size={a.size} opt={a.optimizer} sched={a.scheduler} "
        f"unit={a.schedule_unit} no_decay={a.no_decay} m_dtype={a.first_moment_dtype} "
        f"packing={a.packing} autocast={a.autocast} gemm_dtype={a.gemm_dtype}",
        flush=True,
    )

    start = time.time()
    opt_step = 0
    for micro in range(a.micro_steps):
        with autocast(a.autocast):
            if a.packing:
                ids, labels, seg_ids, pos_ids = packed_batch_from_stream(
                    tokens, micro, a.batch, seq, eos_id=a.pack_separator
                )
                loss = model.loss(ids, labels, segment_ids=seg_ids, position_ids=pos_ids)
            else:
                loss = model.loss(*batch_from_stream(tokens, micro, a.batch, seq))
        (loss / a.accum).backward()
        if (micro + 1) % a.print_every == 0:
            print(f"micro {micro + 1} loss {loss.item():.4f}", flush=True)
        if (micro + 1) % a.accum == 0:
            step_lr = a.lr
            if a.total > 0 and a.scheduler != "none":
                step_idx = opt_step if a.schedule_unit == "optimizer_step" else micro
                step_lr = eval_schedule(
                    a.scheduler,
                    a.lr,
                    float(step_idx),
                    a.warmup,
                    a.total,
                    a.decay_steps,
                    a.min_lr,
                )
            if a.clip > 0:
                torch.nn.utils.clip_grad_norm_(params, a.clip)
            opt.step(lr=step_lr)
            opt.zero_grad()
            opt_step += 1
    print(f"elapsed {time.time() - start:.1f}s")
    if a.val:
        model.eval()
        held_out = np.fromfile(a.val, dtype=np.uint16)
        batches = len(held_out) // (a.batch * seq)
        with torch.no_grad():
            total_loss = 0.0
            for i in range(batches):
                if a.packing:
                    ids, labels, seg_ids, pos_ids = packed_batch_from_stream(
                        held_out, i, a.batch, seq, eos_id=a.pack_separator
                    )
                    total_loss += model.loss(
                        ids, labels, segment_ids=seg_ids, position_ids=pos_ids
                    ).item()
                else:
                    total_loss += model.loss(
                        *batch_from_stream(held_out, i, a.batch, seq)
                    ).item()
        print(f"VAL_LOSS {total_loss / batches:.4f} over {batches} batches")


if __name__ == "__main__":
    main()
