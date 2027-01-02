#!/usr/bin/env python3
"""Check the properties the tokenizer and corpus must have before a run starts.

Every check here is one that a broken corpus would otherwise pass silently:
a tokenizer with compound special merges, oversized super-tokens, multi-digit
tokens, or non-contiguous special IDs; a stream whose ids do not fit the u16
format the loader mmaps; a document separator that was never actually emitted;
SFT labels misaligned with tokens; or a train/val pair that overlaps.

Usage (from the repo root):
    python3 tools/hfcorpus/verify.py --tokenizer-only
    python3 tools/hfcorpus/verify.py [--version 3|2]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TOKBENCH = REPO / "tools/tokbench/target/release/tokbench"
TOKENIZER_DIR = REPO / "models/tokenizers"
TOKENIZER = TOKENIZER_DIR / "nsl_code_v3_v32768.json"
SPECIALS_FILE = TOKENIZER_DIR / "special_tokens_v3.json"
TOKENIZER_V2 = TOKENIZER_DIR / "nsl_mix_v2_t40960_v49152.json"
SPECIALS_V2 = TOKENIZER_DIR / "special_tokens.json"

IGNORE_INDEX = -100
EOS_SURFACE = "<|endoftext|>"

failures: list[str] = []
checks = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global checks
    checks += 1
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{('  — ' + detail) if detail else ''}")
    if not ok:
        failures.append(label)


# Documents shorter than this are left out of the train/val comparison. A
# two-token document ("\n", a lone heading) recurs in any corpus without
# anything having leaked, and counting those would make the check fail on
# every real corpus and so be ignored.
MIN_DOC_TOKENS = 32


def iter_documents(stream: np.ndarray, eos: int, chunk: int = 1 << 24) -> Iterator[tuple[int, int]]:
    """Yield `(start, end)` for every document of a token stream.

    A document is the run of tokens up to, and not including, its separator
    `eos`. A final run with no separator after it is a document too. The
    stream is scanned in chunks so a memory-mapped corpus is never loaded
    whole.
    """
    start = 0
    size = int(stream.size)
    for base in range(0, size, chunk):
        block = np.asarray(stream[base : base + chunk])
        for rel in np.flatnonzero(block == eos):
            end = base + int(rel)
            yield start, end
            start = end + 1
    if start < size:
        yield start, size


def _digest(stream: np.ndarray, start: int, end: int) -> bytes:
    tokens = np.ascontiguousarray(stream[start:end], dtype="<u2")
    return hashlib.blake2b(tokens.tobytes(), digest_size=16).digest()


def shared_documents(
    train: np.ndarray,
    val: np.ndarray,
    eos: int,
    min_tokens: int = MIN_DOC_TOKENS,
) -> tuple[int, int]:
    """Count validation documents that also occur, whole, in the training stream."""
    val_docs: set[bytes] = set()
    for start, end in iter_documents(val, eos):
        if end - start >= min_tokens:
            val_docs.add(_digest(val, start, end))
    shared: set[bytes] = set()
    if val_docs:
        for start, end in iter_documents(train, eos):
            if end - start >= min_tokens:
                digest = _digest(train, start, end)
                if digest in val_docs:
                    shared.add(digest)
    return len(val_docs), len(shared)


def verify_sft_labels(
    tokens: np.ndarray,
    labels: np.ndarray,
    ignore_index: int = IGNORE_INDEX,
) -> tuple[bool, str]:
    """Verify a pre-shifted i32 SFT next-token label stream against its u16 token stream.

    Position `t` in `labels` must either be `ignore_index` (-100) or equal
    `tokens[t + 1]` (matching `DataLoader(..., labels=...)` verbatim alignment).
    The final position `labels[-1]` has no next token and must be `ignore_index`.
    """
    if tokens.size != labels.size:
        return False, f"length mismatch: {tokens.size} tokens vs {labels.size} labels"
    if tokens.size == 0:
        return False, "empty stream"
    if int(labels[-1]) != ignore_index:
        return (
            False,
            f"final label position must be {ignore_index} (no next token), got {int(labels[-1])}",
        )
    supervised_mask = labels != ignore_index
    supervised = int(supervised_mask.sum())
    masked = int(labels.size) - supervised
    if supervised == 0:
        return False, "zero supervised tokens (all -100)"
    if masked == 0:
        return False, "zero masked tokens (prompt turns were not masked)"
    sup_prefix = supervised_mask[:-1]
    mismatches = int(
        (labels[:-1][sup_prefix] != tokens[1:][sup_prefix].astype(np.int32)).sum()
    )
    if mismatches > 0:
        return (
            False,
            f"{mismatches} supervised label(s) disagree with next-token stream tokens[t+1]",
        )
    return True, f"{supervised:,} supervised / {masked:,} masked ({100.0 * supervised / labels.size:.1f}%)"


def main() -> int:
    global failures, checks
    failures = []
    checks = 0

    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, choices=[2, 3], default=3)
    ap.add_argument("--tokenizer-only", action="store_true",
                    help="verify only committed tokenizer + v3 hygiene invariants (no local bins needed)")
    ap.add_argument("--tokens-dir", type=Path, default=None)
    args = ap.parse_args()

    tok_path = TOKENIZER if args.version >= 3 else TOKENIZER_V2
    sp_path = SPECIALS_FILE if args.version >= 3 else SPECIALS_V2

    print("== tokenizer ==")
    if not tok_path.exists():
        print(f"  tokenizer missing: {tok_path}", file=sys.stderr)
        return 1
    tok = json.loads(tok_path.read_text())
    vocab = tok["model"]["vocab"]
    added = {a["content"]: a["id"] for a in tok.get("added_tokens", [])}
    total = len(vocab) + sum(1 for c in added if c not in vocab)
    check(total <= 65536, "vocabulary fits the u16 stream", f"{total} ids")

    sp_record = json.loads(sp_path.read_text()) if sp_path.exists() else {}
    specials = sp_record.get("ids", {})
    check(bool(specials), "reserved ids recorded", f"{len(specials)} surfaces in {sp_path.name}")
    for surface, tid in specials.items():
        check(
            added.get(surface) == tid,
            f"{surface} is one added token at the recorded id",
            f"tokenizer says {added.get(surface)}, record says {tid}",
        )

    if args.version >= 3:
        from train_tokenizer import verify_tokenizer_hygiene

        try:
            hyg = verify_tokenizer_hygiene(
                tok_path,
                sp_record["surfaces"],
                vocab_size=32768,
                max_token_bytes=16,
                single_digit=True,
            )
            check(
                True,
                "v3 tokenizer hygiene invariants",
                f"vocab={hyg['vocab_size']}, specials={hyg['special_id_range']}, "
                f"max_bytes={hyg['max_non_special_token_bytes']}, "
                f"compound_specials=0, multi_digit=0",
            )
        except ValueError as exc:
            check(False, "v3 tokenizer hygiene invariants", str(exc))

    if args.tokenizer_only:
        print(f"\n{checks - len(failures)}/{checks} checks passed")
        if failures:
            print("FAILED: " + "; ".join(failures))
            return 1
        return 0

    print("\n== corpora ==")
    mix = (
        (args.tokens_dir if args.tokens_dir.is_absolute() else REPO / args.tokens_dir)
        if args.tokens_dir is not None
        else (REPO / ("data/tokens/v3" if args.version >= 3 else "data/tokens/mix"))
    )
    manifests = sorted(mix.glob("*.manifest.json")) if mix.is_dir() else []
    check(bool(manifests), "at least one tokenized corpus exists")

    eos = specials.get(EOS_SURFACE)
    for mf in manifests:
        m = json.loads(mf.read_text())
        binp = REPO / m["output"]
        if not binp.exists():
            check(False, f"{binp.name} present")
            continue
        arr = np.memmap(binp, dtype="<u2", mode="r")
        check(
            arr.size == m["tokens"],
            f"{binp.name}: token count matches its manifest",
            f"{arr.size:,} on disk vs {m['tokens']:,} recorded",
        )
        if "max_token_id" in m:
            max_allowed = 32767 if args.version >= 3 else 65535
            check(
                m["max_token_id"] <= max_allowed,
                f"{binp.name}: ids fit vocab",
                f"max {m['max_token_id']} <= {max_allowed}",
            )
        if "composition" in m:
            share = sum(c["share"] for c in m["composition"].values())
            check(
                abs(share - 1.0) < 1e-3,
                f"{binp.name}: composition shares sum to 1",
                f"{share:.5f}",
            )
        if (m.get("doc_sep_token") or "composition" in m) and eos is not None:
            head = np.asarray(arr[: 1 << 24])
            check(
                int((head == eos).sum()) > 0,
                f"{binp.name}: end-of-document id is actually present",
            )
        if "sft_labels" in m:
            lp = REPO / m["sft_labels"]["output"]
            if not lp.exists():
                check(False, f"{lp.name} present")
            else:
                lbls = np.memmap(lp, dtype="<i4", mode="r")
                ok, detail = verify_sft_labels(arr, lbls)
                check(ok, f"{lp.name}: assistant-only SFT label alignment", detail)

    print("\n== train/val disjointness ==")
    for stem in ("web", "sft", "stack"):
        train = mix / f"{stem}_train.bin"
        val = mix / f"{stem}_val.bin"
        if not (train.exists() and val.exists()):
            absent = [p.name for p in (train, val) if not p.exists()]
            check(
                False,
                f"{stem} train/val disjointness could not be checked",
                f"missing {', '.join(absent)}",
            )
            continue
        a = np.memmap(train, dtype="<u2", mode="r")
        b = np.memmap(val, dtype="<u2", mode="r")
        n = min(1 << 20, a.size, b.size)
        check(
            not np.array_equal(np.asarray(a[:n]), np.asarray(b[:n])),
            f"{stem} train and val heads differ",
        )
        check(
            not np.array_equal(np.asarray(a[-n:]), np.asarray(b[-n:])),
            f"{stem} val is not a suffix of the train stream",
        )
        if eos is None:
            check(
                False,
                f"{stem} train/val documents could not be compared",
                "no end-of-document id recorded, so documents cannot be told apart",
            )
            continue
        val_docs, shared = shared_documents(a, b, eos)
        check(
            val_docs > 0,
            f"{stem} val has documents to compare",
            f"{val_docs:,} of at least {MIN_DOC_TOKENS} tokens",
        )
        check(
            shared == 0,
            f"{stem} val shares no document with train",
            f"{shared:,} of {val_docs:,} validation documents "
            f"(>= {MIN_DOC_TOKENS} tokens) also occur in train",
        )

    print("\n== stack repo-id disjointness ==")
    train_dir = REPO / "data/hf/stack/data"
    val_dir = REPO / "data/hf/stack-val/data"
    if not (train_dir.is_dir() and (any(val_dir.glob("*.parquet")) if val_dir.is_dir() else False)):
        check(
            False,
            "stack repo-id disjointness could not be checked",
            "stack or stack-val parquet missing",
        )
    else:
        import pyarrow.parquet as pq

        def ids(d):
            out = set()
            for f in sorted(d.glob("*.parquet")):
                out.update(pq.read_table(f, columns=["repo_id"])["repo_id"].to_pylist())
            return out

        train_ids = ids(train_dir)
        val_ids = ids(val_dir)
        overlap = train_ids & val_ids
        check(len(train_ids) > 0, "stack train carries repositories", f"{len(train_ids)} repos")
        check(len(val_ids) > 0, "stack-val carries repositories", f"{len(val_ids)} repos")
        check(
            not overlap,
            f"stack train ({len(train_ids)} repos) and val "
            f"({len(val_ids)} repos) share no repo_id",
            f"{len(overlap)} shared",
        )

    print("\n== benchmark decontamination record ==")
    decon = REPO / "data/text/decontamination.json"
    if not decon.exists():
        check(False, "decontamination report exists", "run tools/hfcorpus/decontaminate.py")
    else:
        rep = json.loads(decon.read_text())
        check(bool(rep.get("method")), "decontamination method is stated")
        required_clean = (
            ("stack-train", "sft-train", "val-stack", "val-web", "val-sft")
            if args.version >= 3
            else ("val-stack", "val-web", "val-sft")
        )
        for name in required_clean:
            entry = rep.get("sets", {}).get(name)
            if entry is None:
                check(False, f"decontamination covers {name}", "not scanned")
            else:
                check(
                    entry.get("contaminated_documents") == 0,
                    f"{name} is clean of benchmark text",
                    f"{entry.get('contaminated_documents')} contaminated",
                )

    print(f"\n{checks - len(failures)}/{checks} checks passed")
    if failures:
        print("FAILED: " + "; ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
