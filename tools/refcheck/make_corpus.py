#!/usr/bin/env python3
"""Encode the repository's own tracked text into a u16 token stream.

The checks here need tokens with real structure, and the corpora the recipes train
on are local data that a fresh checkout does not have. This builds a stand-in from
what every checkout does have — the tracked source and documentation — with the
committed Tokenizer v3 (`models/tokenizers/nsl_code_v3_v32768.json`), appending
structural `<|endoftext|>` document separators so both unpacked and packed
(`--packing`) refchecks work out of the box.

    tools/refcheck/make_corpus.py refcheck-work/data
"""

from __future__ import annotations

import argparse
import random
import subprocess
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[2]
DEFAULT_TOKENIZER = REPO / "models/tokenizers/nsl_code_v3_v32768.json"
EXTENSIONS = {".rs", ".nsl", ".md", ".py", ".toml", ".sh", ".json", ".yml"}
VAL_TOKENS = 262_144
MAX_FILE_BYTES = 2_000_000


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "out_dir", type=Path, help="directory to write train.bin and val.bin into"
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=DEFAULT_TOKENIZER,
        help="tokenizer JSON path (default: models/tokenizers/nsl_code_v3_v32768.json)",
    )
    parser.add_argument(
        "--doc-sep-token",
        default="<|endoftext|>",
        help="structural separator emitted after each file (empty string disables)",
    )
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    listed = subprocess.run(
        ["git", "-C", str(REPO), "ls-files"], capture_output=True, text=True, check=True
    )
    files = [
        f
        for f in listed.stdout.splitlines()
        if Path(f).suffix in EXTENSIONS
        and "CHANGELOG" not in f
        and not f.startswith("models/tokenizers/")
    ]
    random.Random(1234).shuffle(files)  # a fixed order, so the stream is reproducible
    texts: list[str] = []
    for name in files:
        path = REPO / name
        try:
            if path.stat().st_size <= MAX_FILE_BYTES:
                texts.append(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, OSError):
            continue
    tok_path = args.tokenizer if args.tokenizer.is_absolute() else REPO / args.tokenizer
    tokenizer = Tokenizer.from_file(str(tok_path))
    vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)
    eos_id = tokenizer.token_to_id(args.doc_sep_token) if args.doc_sep_token else None
    if args.doc_sep_token and eos_id is None:
        raise SystemExit(
            f"{tok_path}: separator token {args.doc_sep_token!r} not in vocabulary"
        )
    parts: list[np.ndarray] = []
    for enc in tokenizer.encode_batch(texts):
        ids = list(enc.ids)
        if eos_id is not None:
            ids.append(eos_id)
        parts.append(np.asarray(ids, dtype=np.uint16))
    stream = np.concatenate(parts)
    val_len = min(VAL_TOKENS, len(stream) // 5)
    train, val = stream[:-val_len], stream[-val_len:]
    train.tofile(out_dir / "train.bin")
    val.tofile(out_dir / "val.bin")
    counts = np.bincount(train, minlength=vocab_size).astype(np.float64)
    p = counts[counts > 0] / counts.sum()
    print(
        f"{len(texts)} files -> {len(train)} train + {len(val)} held-out tokens "
        f"(vocab={vocab_size}, eos={eos_id})"
    )
    print(
        f"unigram entropy of the train stream: {-(p * np.log(p)).sum():.3f} nats "
        f"(a model that has learned nothing but token frequencies scores this)"
    )


if __name__ == "__main__":
    main()
