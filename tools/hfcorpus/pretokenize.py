#!/usr/bin/env python3
"""Encode text shards into the flat u16 token stream NSL's DataLoader mmaps.

The on-disk format is what `load_mmap(path, 3)` already expects and is not
changed here: little-endian u16 token ids, no header, no padding. Tokenizer v3
(`VOCAB_SIZE = 32768`, 16 contiguous tail-reserved specials `32752..32767`)
fits comfortably inside the u16 id space.

Each shard is encoded independently and the results are concatenated. That is
exact, not approximate: `tokbench pretokenize` carries no encoder state across
documents, so shard-then-concatenate is byte-identical to encoding one giant
corpus file. Sharding stays: both backends still read a whole shard into
memory, and the roster/cache machinery below is what makes a multi-shard run
resumable.

`--doc-sep-token` puts one end-of-document id between documents.

`--emit-sft-labels` emits a sibling little-endian i32 label stream
(`<out_stem>_labels.bin`, or `--sft-labels-out`) pre-shifted by +1 for
next-token prediction (`labels[t] = tokens[t + 1]` at supervised positions,
matching NSL's verbatim `DataLoader(tokens, labels=...)` contract): `-100`
where the next token belongs to system/user/tool/tool_result turns or ChatML
headers (and at the final stream index `n - 1`), and real next-token IDs
starting from the final token of `<|im_start|>assistant\n` through predicting
the closing `<|im_end|>` (including `<|think|>`, `</think>`, `<|tool_call|>`).

Usage (from the repo root):
    python3 tools/hfcorpus/pretokenize.py \
        --text data/text/web-train --out data/tokens/v3/web_train.bin
    python3 tools/hfcorpus/pretokenize.py \
        --text data/text/sft-train --out data/tokens/v3/sft_train.bin --emit-sft-labels
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TOKBENCH = REPO / "tools/tokbench/target/release/tokbench"
DEFAULT_TOKENIZER = REPO / "models/tokenizers/nsl_code_v3_v32768.json"

IGNORE_INDEX = -100
IM_START_SURFACE = "<|im_start|>"
IM_END_SURFACE = "<|im_end|>"
TOOL_RESULT_SURFACE = "<|tool_result|>"
EOS_SURFACE = "<|endoftext|>"


def rel(path: Path) -> str:
    """Repo-relative when the path is inside the repo, absolute otherwise."""
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def _byte_level_inverse() -> dict[str, int]:
    table: dict[str, int] = {}
    extra = 0
    for b in range(256):
        if (0x21 <= b <= 0x7E) or (0xA1 <= b <= 0xAC) or (0xAE <= b <= 0xFF):
            table[chr(b)] = b
        else:
            table[chr(256 + extra)] = b
            extra += 1
    return table


_BYTE_INVERSE = _byte_level_inverse()


def load_tokenizer_decode_map(tokenizer_path: Path) -> tuple[dict[int, str], dict[str, int]]:
    """Return `(id_to_text, added_ids)` from a tokenizer JSON without extra deps."""
    tok = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    id_to_text: dict[int, str] = {}
    for surface, tid in tok["model"]["vocab"].items():
        raw = bytes(_BYTE_INVERSE[ch] for ch in surface)
        id_to_text[int(tid)] = raw.decode("utf-8", errors="replace")
    added_ids: dict[str, int] = {}
    for entry in tok.get("added_tokens", []):
        tid = int(entry["id"])
        content = entry["content"]
        id_to_text[tid] = content
        added_ids[content] = tid
    return id_to_text, added_ids


def build_sft_labels(
    tokens: np.ndarray,
    id_to_text: dict[int, str],
    im_start_id: int,
    im_end_id: int,
    tool_result_id: int | None = None,
    ignore_index: int = IGNORE_INDEX,
) -> np.ndarray:
    """Build pre-shifted assistant-only SFT next-token labels for `tokens`.

    NSL's `DataLoader(tokens, labels=sft_labels)` copies explicit `labels`
    verbatim position-for-position (without adding a +1 shift), so position `t`
    in the returned array carries the target token `tokens[t + 1]` to predict
    from `tokens[0..=t]`, or `ignore_index` (`-100`) when masked.

    Every position whose next token falls in system, user, or tool/tool_result
    turns — as well as ChatML headers (`<|im_start|>role\\n`), inter-turn
    whitespace, document separators, and the final stream position `n - 1` —
    receives `ignore_index` (`-100`). Positions predicting assistant completion
    tokens (starting at the final token of `<|im_start|>assistant\\n` predicting
    the first assistant token, up through the last content token predicting the
    closing `<|im_end|>`) receive `tokens[t + 1]`. If `tool_result_id` appears
    inside an assistant turn, masking begins on `tool_result_id` itself (so the
    preceding position receives `ignore_index`) and continues until the turn
    closes.
    """
    n = int(tokens.size)
    labels = np.full(n, ignore_index, dtype="<i4")
    tok_list = tokens.tolist()

    i = 0
    while i < n:
        if tok_list[i] != im_start_id:
            i += 1
            continue

        # Parse role header: tokens after `<|im_start|>` up to the first newline.
        j = i + 1
        header_chunks: list[str] = []
        found_newline = False
        while j < n and tok_list[j] != im_end_id and tok_list[j] != im_start_id:
            piece = id_to_text.get(tok_list[j], "")
            header_chunks.append(piece)
            if "\n" in piece:
                found_newline = True
                j += 1
                break
            j += 1

        if not found_newline:
            i = j
            continue

        role = "".join(header_chunks).split("\n", 1)[0].strip()

        # Scan body through closing `<|im_end|>`.
        # Position `k - 1` predicts next token `tokens[k]`, matching
        # `DataLoader(..., labels=...)` verbatim alignment.
        k = j
        masked_by_tool_result = False
        while k < n and tok_list[k] != im_start_id:
            tid = tok_list[k]
            if tid == im_end_id:
                if role == "assistant" and not masked_by_tool_result and k > 0:
                    labels[k - 1] = tid
                k += 1
                break
            if tool_result_id is not None and tid == tool_result_id:
                masked_by_tool_result = True
            if role == "assistant" and not masked_by_tool_result and k > 0:
                labels[k - 1] = tid
            k += 1
        i = k

    return labels


def encode_shard(
    tokenizer: Path,
    shard: Path,
    out: Path,
    doc_sep: str | None,
    backend: str,
) -> int:
    cmd = [
        str(TOKBENCH),
        "pretokenize",
        "--tokenizer",
        str(tokenizer),
        "--corpus",
        str(shard),
        "--out",
        str(out),
        "--backend",
        backend,
    ]
    if doc_sep:
        cmd += ["--doc-sep-token", doc_sep]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise SystemExit(f"tokbench pretokenize failed on {shard.name}")
    print(f"[encode] {shard.name}: {proc.stdout.strip()}", flush=True)
    return out.stat().st_size // 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", type=Path, required=True, help="directory of *.txt shards")
    ap.add_argument("--out", type=Path, required=True, help="destination .bin")
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    ap.add_argument(
        "--doc-sep-token",
        default=EOS_SURFACE,
        help="pass an empty string to emit no boundary",
    )
    ap.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "fast", "hf"],
        help="tokbench encoding backend (`auto` uses `fast` for line-split "
        "tokenizers and `hf` for word-bounded pre-tokenizers such as v3 `code`). "
        "The cache key includes the backend so switching discards cached parts.",
    )
    ap.add_argument(
        "--emit-sft-labels",
        action="store_true",
        help="also emit a parallel little-endian i32 SFT label stream "
        "(-100 on system/user/tool_result turns; token IDs on assistant turns)",
    )
    ap.add_argument(
        "--sft-labels-out",
        type=Path,
        default=None,
        help="destination path for SFT labels when --emit-sft-labels is set "
        "(default: sibling <out_stem>_labels.bin)",
    )
    ap.add_argument(
        "--reap",
        action="store_true",
        help="delete each text shard once encoded, to bound peak disk",
    )
    ap.add_argument(
        "--clean-parts",
        action="store_true",
        help="remove the per-shard .bin parts after concatenating. They "
        "are kept by default because they make a multi-shard run resumable",
    )
    args = ap.parse_args()

    text_dir = args.text if args.text.is_absolute() else REPO / args.text
    out = args.out if args.out.is_absolute() else REPO / args.out
    tokenizer = args.tokenizer if args.tokenizer.is_absolute() else REPO / args.tokenizer
    shards = sorted(text_dir.glob("*.txt"))
    if not tokenizer.exists():
        raise SystemExit(f"tokenizer not found: {tokenizer}")

    out.parent.mkdir(parents=True, exist_ok=True)
    scratch = out.parent / f".{out.stem}.parts"
    scratch.mkdir(parents=True, exist_ok=True)

    key = {
        "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
        "doc_sep_token": args.doc_sep_token or None,
        "backend": args.backend,
    }
    keyfile = scratch / "cache_key.json"
    stale_reason = None
    if keyfile.exists():
        if json.loads(keyfile.read_text()) != key:
            stale_reason = "tokenizer, separator, or backend changed"
    elif any(scratch.glob("*.bin")):
        stale_reason = "cached parts carry no tokenizer key"
    if stale_reason:
        print(f"[encode] {stale_reason} — discarding cached parts", flush=True)
        for stale in scratch.glob("*.bin"):
            stale.unlink()
        (scratch / "roster.json").unlink(missing_ok=True)
    keyfile.write_text(json.dumps(key, indent=2))

    extract_manifest = text_dir / "manifest.json"
    extract_shas: dict[str, str] = {}
    if extract_manifest.exists():
        for e in json.loads(extract_manifest.read_text()).get("shards", []):
            extract_shas[e["file"]] = e.get("sha256", "")

    roster_file = scratch / "roster.json"
    if roster_file.exists():
        roster = json.loads(roster_file.read_text())
        present = {s.name for s in shards}
        missing = [
            r
            for r in roster
            if r["shard"] not in present
            and not (scratch / f"{Path(r['shard']).stem}.bin").exists()
        ]
        if missing:
            raise SystemExit(
                f"{len(missing)} shard(s) from the recorded roster are gone and were "
                f"never encoded (first: {missing[0]['shard']}). Re-extract the text "
                f"or delete {scratch} to start over."
            )
        rostered = {r["shard"] for r in roster}
        extras = sorted(present - rostered)
        if extras:
            raise SystemExit(
                f"{len(extras)} shard(s) on disk are not in the recorded roster "
                f"(first: {extras[0]}) — the text was re-extracted after encoding "
                f"began. Delete {scratch} to re-encode the new extraction."
            )
        for r in roster:
            sp = text_dir / r["shard"]
            if sp.exists() and sp.stat().st_size != r["bytes"]:
                raise SystemExit(
                    f"{r['shard']}: on-disk size {sp.stat().st_size} != roster "
                    f"{r['bytes']} — re-extracted in place. Delete {scratch} to "
                    "re-encode."
                )
            want = r.get("sha256")
            got = extract_shas.get(r["shard"])
            if want and got and want != got:
                raise SystemExit(
                    f"{r['shard']}: extractor manifest sha256 {got[:12]}… != "
                    f"roster {want[:12]}… — re-extracted in place. Delete "
                    f"{scratch} to re-encode."
                )
    else:
        if not shards:
            raise SystemExit(f"no *.txt shards under {text_dir} and no recorded roster")
        roster = [
            {"shard": s.name, "bytes": s.stat().st_size, "sha256": extract_shas.get(s.name)}
            for s in shards
        ]
        roster_file.write_text(json.dumps(roster, indent=2))

    started = time.time()
    parts: list[dict] = []
    text_bytes = 0
    for entry in roster:
        shard = text_dir / entry["shard"]
        text_bytes += entry["bytes"]
        part = scratch / f"{Path(entry['shard']).stem}.bin"
        if not part.exists():
            if not shard.exists():
                raise SystemExit(f"shard {shard} is missing and has no encoded part")
            n = encode_shard(tokenizer, shard, part, args.doc_sep_token or None, args.backend)
        else:
            n = part.stat().st_size // 2
            print(f"[encode] {entry['shard']}: cached ({n:,} tokens)", flush=True)
        parts.append({"shard": entry["shard"], "tokens": n})
        if args.reap and shard.exists():
            shard.unlink()

    # Concatenate. Streamed rather than read-then-write so peak memory stays at
    # one buffer regardless of corpus size.
    digest = hashlib.sha256()
    total = 0
    with out.open("wb") as dst:
        for part in parts:
            src = scratch / f"{Path(part['shard']).stem}.bin"
            with src.open("rb") as fh:
                while chunk := fh.read(1 << 24):
                    dst.write(chunk)
                    digest.update(chunk)
            total += part["tokens"]

    stream = np.memmap(out, dtype="<u2", mode="r")
    max_id = 0
    for start in range(0, stream.size, 1 << 26):
        block = stream[start : start + (1 << 26)]
        if block.size:
            max_id = max(max_id, int(block.max()))
    del stream

    sft_labels_meta: dict | None = None
    if args.emit_sft_labels:
        id_to_text, added_ids = load_tokenizer_decode_map(tokenizer)
        if IM_START_SURFACE not in added_ids or IM_END_SURFACE not in added_ids:
            raise SystemExit(
                f"--emit-sft-labels requires ChatML special tokens in {tokenizer}"
            )
        im_start_id = added_ids[IM_START_SURFACE]
        im_end_id = added_ids[IM_END_SURFACE]
        tool_result_id = added_ids.get(TOOL_RESULT_SURFACE)

        labels_out = (
            (args.sft_labels_out if args.sft_labels_out.is_absolute() else REPO / args.sft_labels_out)
            if args.sft_labels_out is not None
            else out.with_name(f"{out.stem}_labels.bin")
        )
        labels_out.parent.mkdir(parents=True, exist_ok=True)
        labels_digest = hashlib.sha256()
        supervised = 0
        masked = 0
        with labels_out.open("wb") as lfh:
            for part in parts:
                src = scratch / f"{Path(part['shard']).stem}.bin"
                toks = np.fromfile(src, dtype="<u2")
                lbls = build_sft_labels(
                    toks,
                    id_to_text,
                    im_start_id=im_start_id,
                    im_end_id=im_end_id,
                    tool_result_id=tool_result_id,
                )
                blob = lbls.tobytes()
                lfh.write(blob)
                labels_digest.update(blob)
                sup_n = int((lbls != IGNORE_INDEX).sum())
                supervised += sup_n
                masked += int(lbls.size) - sup_n
        sft_labels_meta = {
            "output": rel(labels_out),
            "dtype": "i32",
            "ignore_index": IGNORE_INDEX,
            "tokens": total,
            "supervised_tokens": supervised,
            "masked_tokens": masked,
            "supervised_fraction": round(supervised / total, 5) if total else 0.0,
            "sha256": labels_digest.hexdigest(),
        }
        print(
            f"[sft-labels] {supervised:,}/{total:,} tokens supervised "
            f"({100.0 * supervised / max(total, 1):.1f}%) -> {labels_out}",
            flush=True,
        )

    elapsed = time.time() - started
    manifest = {
        "output": rel(out),
        "tokenizer": rel(tokenizer),
        "doc_sep_token": args.doc_sep_token or None,
        "text_bytes": text_bytes,
        "tokens": total,
        "bytes_per_token": round(text_bytes / total, 4) if total else None,
        "max_token_id": max_id,
        "sha256": digest.hexdigest(),
        "shards": parts,
    }
    if sft_labels_meta is not None:
        manifest["sft_labels"] = sft_labels_meta
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    if args.clean_parts:
        for part in parts:
            (scratch / f"{Path(part['shard']).stem}.bin").unlink(missing_ok=True)
        keyfile.unlink(missing_ok=True)
        roster_file.unlink(missing_ok=True)
        scratch.rmdir()
    print(
        f"[done] {total:,} tokens ({out.stat().st_size / 1e9:.2f} GB) "
        f"from {text_bytes / 1e9:.2f} GB text = {text_bytes / total:.3f} B/tok, "
        f"max id {max_id}, {elapsed / 60:.1f} min -> {out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
