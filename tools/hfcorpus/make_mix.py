#!/usr/bin/env python3
"""Interleave tokenized corpora into one training stream at a chosen ratio.

NSL's `load_mmap(path, 3)` takes a single file, so a mixture has to be
materialized rather than expressed as a loader weight. Mixing happens HERE, on
token ids, rather than back at the text stage, so changing the ratio costs one
pass over the .bin files instead of a full retokenization.

Documents are located by the `<|endoftext|>` id that `pretokenize.py` writes
after each one, and are emitted whole. Interleaving is document-granular and
seeded: a mixture that appended the code corpus after the web corpus would give
the model no code at all until the end of the epoch, and one that cut at token
offsets would splice unrelated documents into single windows.

Where the added documents go is `--placement`. In v3 the default is `token`,
which spreads added documents uniformly over the base corpus's TOKEN positions
so the local mixture share is invariant to base document length. Pass
`--placement document` to reproduce legacy v2 mixtures built over document
indices.

Curriculum presets (`--preset`):
  base    60% Stack-FIM / 35% FineWeb / 5% NSL+math (token-uniform placement)
  anneal  50% Stack-FIM / 30% SFT / 20% NSL+math (high-quality cooldown stage)

Usage (from the repo root):
    python3 tools/hfcorpus/make_mix.py --preset base --tokens-dir data/tokens/v3
    python3 tools/hfcorpus/make_mix.py --preset anneal --tokens-dir data/tokens/v3
    python3 tools/hfcorpus/make_mix.py \
        --base data/tokens/v3/web_train.bin \
        --add data/tokens/v3/stack_train.bin:0.60 \
        --add data/tokens/v3/nsl_train.bin:0.05 \
        --out data/tokens/v3/pretrain_train.bin
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PLACEMENT = "token"
PLACEMENTS = ("document", "token")

# Curriculum mixture presets for v3 pretraining & WSD cooldown annealing.
PRESETS: dict[str, dict] = {
    "base": {
        "description": "60% Stack-FIM / 35% FineWeb / 5% NSL+math",
        "base": "web_train.bin",
        "base_share": 0.35,
        "adds": [
            ("stack_train.bin", 0.60),
            ("nsl_train.bin", 0.05),
        ],
        "adds_with_math": [
            ("stack_train.bin", 0.60),
            ("nsl_train.bin", 0.025),
            ("math_train.bin", 0.025),
        ],
        "default_out": "pretrain_train.bin",
    },
    "anneal": {
        "description": "50% Stack-FIM / 30% SFT / 20% NSL+math high-quality cooldown",
        "base": "stack_train.bin",
        "base_share": 0.50,
        "adds": [
            ("sft_train.bin", 0.30),
            ("nsl_train.bin", 0.20),
        ],
        "adds_with_math": [
            ("sft_train.bin", 0.30),
            ("nsl_train.bin", 0.15),
            ("math_train.bin", 0.05),
        ],
        "default_out": "anneal_train.bin",
    },
}


def resolve_preset(name: str, tokens_dir: Path) -> tuple[Path, list[str], Path]:
    """Resolve a named curriculum preset into `(base_path, add_specs, out_path)`."""
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; expected one of {sorted(PRESETS)}")
    spec = PRESETS[name]
    base_path = tokens_dir / spec["base"]
    has_math = (tokens_dir / "math_train.bin").exists()
    pairs = spec["adds_with_math"] if has_math else spec["adds"]
    add_specs = [f"{tokens_dir / fname}:{share}" for fname, share in pairs]
    out_path = tokens_dir / spec["default_out"]
    return base_path, add_specs, out_path


def rel(path: Path) -> str:
    """Repo-relative when the path is inside the repo, absolute otherwise."""
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def load_specials(version: int = 3) -> dict[str, int]:
    """Reserved ids, preferring the committed copy for the requested version."""
    candidates = (
        [
            REPO / "models/tokenizers/special_tokens_v3.json",
            REPO / "data/tokenizer/special_tokens_v3.json",
            REPO / "models/tokenizers/special_tokens.json",
        ]
        if version >= 3
        else [
            REPO / "models/tokenizers/special_tokens.json",
            REPO / "data/tokenizer/special_tokens.json",
        ]
    )
    for path in candidates:
        if path.exists():
            return json.loads(path.read_text())["ids"]
    raise SystemExit("no special_tokens JSON found — run train_tokenizer.py first")


def document_offsets(tokens: np.ndarray, eos: int) -> np.ndarray:
    """Start/end indices `[start, end)` of each document, given a trailing eos per doc.

    Scanned in blocks: `tokens == eos` over a 10B-token stream would materialize
    a 10 GB boolean mask before flatnonzero ever saw it.
    """
    found = []
    block = 1 << 26
    for start in range(0, tokens.size, block):
        hits = np.flatnonzero(tokens[start : start + block] == eos)
        if hits.size:
            found.append(hits + start)
    ends = np.concatenate(found) if found else np.empty(0, dtype=np.int64)
    if ends.size == 0:
        raise SystemExit(
            "no end-of-document id in this stream — it was encoded without "
            "--doc-sep-token, so documents cannot be located"
        )
    if ends[-1] != tokens.size - 1:
        raise SystemExit(
            f"stream does not end with the end-of-document id: "
            f"{tokens.size - 1 - ends[-1]} trailing token(s) after the last "
            "eos would be silently dropped. Re-encode with --doc-sep-token."
        )
    starts = np.empty(ends.size, dtype=np.int64)
    starts[0] = 0
    starts[1:] = ends[:-1] + 1
    return np.stack([starts, ends + 1], axis=1)


def injection_key(
    rng: random.Random,
    base_docs: np.ndarray,
    base_tokens: int,
    placement: str,
) -> float:
    """Where one injected document sorts among the base documents.

    Base document `i` has key `float(i)`; an injected document with a key in
    `[i, i + 1)` is emitted after it (and before base document `i + 1`).

    `document`: uniform over the document index, one `rng.uniform` draw. This
    is the placement legacy v2 mixtures used, and the draw sequence is
    unchanged so a seed reproduces its old output.

    `token`: a uniform token position of the base stream, mapped to the base
    document that holds it. A base document of 1000 tokens is then ten times
    as likely to be followed by an injection as one of 100, so injections
    are spread evenly over tokens.
    """
    if placement == "document":
        return rng.uniform(0, len(base_docs))
    if placement == "token":
        position = rng.uniform(0, base_tokens)
        index = int(np.searchsorted(base_docs[:, 0], position, side="right")) - 1
        index = min(max(index, 0), len(base_docs) - 1)
        start, end = base_docs[index]
        return index + min(max((position - start) / (end - start), 0.0), 1.0 - 1e-9)
    raise ValueError(f"placement must be one of {PLACEMENTS}, got {placement!r}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default=None,
        help="curriculum preset: 'base' (60%% Stack-FIM / 35%% FineWeb / 5%% NSL+math) "
        "or 'anneal' (50%% Stack-FIM / 30%% SFT / 20%% NSL+math)",
    )
    ap.add_argument(
        "--tokens-dir",
        type=Path,
        default=REPO / "data/tokens/v3",
        help="directory of per-source .bin files used by --preset (default: data/tokens/v3)",
    )
    ap.add_argument("--base", type=Path, default=None)
    ap.add_argument(
        "--add",
        action="append",
        default=[],
        help="PATH:SHARE, e.g. data/tokens/v3/stack_train.bin:0.60",
    )
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument(
        "--placement",
        choices=PLACEMENTS,
        default=DEFAULT_PLACEMENT,
        help="spread added documents uniformly over the base corpus's token "
        "positions (default in v3) or document index (legacy v2)",
    )
    ap.add_argument(
        "--tokenizer-version",
        type=int,
        choices=[2, 3],
        default=3,
        help="special-token version for locating <|endoftext|> (default: 3)",
    )
    ap.add_argument(
        "--eos-id",
        type=int,
        default=None,
        help="explicit end-of-document token id (overrides special_tokens lookup)",
    )
    args = ap.parse_args()

    if args.preset is not None:
        tdir = args.tokens_dir if args.tokens_dir.is_absolute() else REPO / args.tokens_dir
        preset_base, preset_adds, preset_out = resolve_preset(args.preset, tdir)
        base_path = (
            (args.base if args.base.is_absolute() else REPO / args.base)
            if args.base is not None
            else preset_base
        )
        add_specs = args.add if args.add else preset_adds
        out = (
            (args.out if args.out.is_absolute() else REPO / args.out)
            if args.out is not None
            else preset_out
        )
    else:
        if args.base is None or args.out is None:
            raise SystemExit("pass --preset {base,anneal} or both --base and --out")
        base_path = args.base if args.base.is_absolute() else REPO / args.base
        add_specs = args.add
        out = args.out if args.out.is_absolute() else REPO / args.out

    eos = (
        args.eos_id
        if args.eos_id is not None
        else load_specials(args.tokenizer_version)["<|endoftext|>"]
    )

    base = np.memmap(base_path, dtype="<u2", mode="r")
    base_docs = document_offsets(base, eos)
    print(f"[mix] base {base_path.name}: {base.size:,} tokens, {len(base_docs):,} docs", flush=True)

    adds = []
    total_share = 0.0
    for spec in add_specs:
        path_str, sep, share_str = spec.rpartition(":")
        if not sep or not path_str:
            raise SystemExit(f"--add wants PATH:SHARE, got {spec!r}")
        try:
            share = float(share_str)
        except ValueError:
            raise SystemExit(f"--add share is not a number: {spec!r}") from None
        if not 0 < share < 1:
            raise SystemExit(f"--add share must be in (0, 1), got {share}")
        total_share += share
        p = Path(path_str)
        p = p if p.is_absolute() else REPO / p
        arr = np.memmap(p, dtype="<u2", mode="r")
        docs = document_offsets(arr, eos)
        adds.append({"path": p, "tokens": arr, "docs": docs, "share": share})
        print(
            f"[mix] add  {p.name}: {arr.size:,} tokens, {len(docs):,} docs, target {share:.1%}",
            flush=True,
        )

    if total_share >= 1.0:
        raise SystemExit(f"added shares sum to {total_share:.3f}; must be < 1.0")

    base_share = 1.0 - total_share
    final_total = int(base.size / base_share)

    for a in adds:
        want = int(final_total * a["share"])
        epochs = want / a["tokens"].size
        a["want"] = want
        a["epochs"] = epochs
        print(
            f"[mix] {a['path'].name}: {want:,} tokens of {a['tokens'].size:,} "
            f"= {epochs:.2f} epochs of that corpus",
            flush=True,
        )

    rng = random.Random(args.seed)

    schedule: list[tuple[int, int]] = [(-1, i) for i in range(len(base_docs))]
    for ai, a in enumerate(adds):
        emitted = 0
        picks = []
        di = 0
        while emitted < a["want"]:
            start, end = a["docs"][di % len(a["docs"])]
            picks.append(di % len(a["docs"]))
            emitted += end - start
            di += 1
        for p in picks:
            schedule.append((ai, p))
        print(f"[mix] {a['path'].name}: {len(picks):,} document emissions", flush=True)

    keyed = []
    for src, idx in schedule:
        if src == -1:
            keyed.append((float(idx), src, idx))
        else:
            keyed.append(
                (injection_key(rng, base_docs, int(base.size), args.placement), src, idx)
            )
    keyed.sort(key=lambda t: t[0])

    out.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    written = 0
    for a in adds:
        a["key"] = rel(a["path"])
    if len({a["key"] for a in adds}) != len(adds):
        raise SystemExit("two --add entries resolve to the same path")
    counts = {"base": 0, **{a["key"]: 0 for a in adds}}
    with out.open("wb") as fh:
        buf = []
        buf_tokens = 0
        for _, src, idx in keyed:
            if src == -1:
                start, end = base_docs[idx]
                chunk = base[start:end]
                counts["base"] += int(end - start)
            else:
                a = adds[src]
                start, end = a["docs"][idx]
                chunk = a["tokens"][start:end]
                counts[a["key"]] += int(end - start)
            buf.append(chunk)
            buf_tokens += chunk.size
            if buf_tokens >= (1 << 23):
                blob = np.concatenate(buf).tobytes()
                fh.write(blob)
                digest.update(blob)
                written += buf_tokens
                buf, buf_tokens = [], 0
        if buf:
            blob = np.concatenate(buf).tobytes()
            fh.write(blob)
            digest.update(blob)
            written += buf_tokens

    manifest = {
        "output": rel(out),
        "preset": args.preset,
        "seed": args.seed,
        "placement": args.placement,
        "eos_id": int(eos),
        "tokens": int(written),
        "sha256": digest.hexdigest(),
        "composition": {
            k: {"tokens": int(v), "share": round(v / written, 5)}
            for k, v in counts.items()
        },
        "repetition": {a["key"]: round(a["epochs"], 3) for a in adds},
    }
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"\n[mix] {written:,} tokens -> {out} ({out.stat().st_size / 1e9:.2f} GB), "
        f"added documents placed uniformly by base {args.placement}"
    )
    for k, v in counts.items():
        print(f"       {k:<24} {v:>14,}  {v / written:6.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
