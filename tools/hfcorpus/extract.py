#!/usr/bin/env python3
"""Render the downloaded parquet into the NUL-separated text shards tokbench eats.

`tokbench pretokenize` splits its input corpus on U+0000 and encodes each piece
as one document, so that is the interchange format here. Output is written as
size-bounded shards because tokbench reads a whole corpus file into memory
(both backends; the legacy `hf` backend additionally holds the entire encoded
stream); a single 40 GB corpus file would not fit. Sharding also carries the
resume machinery in pretokenize.py. It is exact rather than approximate: the
encoder carries no state across documents, so concatenating per-shard token
streams gives byte-identical output to encoding the whole corpus at once.

Four renderers:

  fineweb  the `text` column, one document per row, in file-then-row order.
  distill  `messages_json` rendered to ChatML, one conversation per document.
           In v3 mode, `reasoning_content` is wrapped in `<|think|>...</think>`.
  stack    `HuggingFaceCode/stack-v3-train`. Each parquet ROW is a repository and
           the code lives inline in a `files[]` array, so a row renders as one
           document of `<|repo_name|>repo\n<|file_sep|>path\ncontent` per file --
           which is the point of the repo grouping: the model sees a project, not
           shuffled files. Repos beyond `--max-doc-bytes` are split across several
           documents rather than dropped, so one enormous monorepo cannot dominate
           a shard. The split falls BETWEEN files -- cutting inside one would hand
           the model half a function -- so a single oversized file still produces a
           document larger than the cap.
  code     `data/tokcorpus/combined_train.txt`, already NUL-separated, passed
           through the same sanitizer (and optional FIM transform).

FILL-IN-THE-MIDDLE (FIM, v3). Code sources (`stack` train/all and `code`) apply
deterministic document-level PSM (`<|fim_prefix|>P<|fim_suffix|>S<|fim_middle|>M`)
and SPM (`<|fim_prefix|><|fim_suffix|>S<|fim_middle|>PM`) transforms at
`--fim-rate` (default 0.5) with `--fim-spm-ratio` (default 0.5), seeded by
`--fim-seed`. Split points always land inside sanitized file bodies (never
slicing `<|repo_name|>` or `<|file_sep|>` headers), and decontamination runs
BEFORE FIM so a mid-line cut can never mask a contaminated benchmark line.

DECONTAMINATION (v3). `--drop-contaminated` defaults to ON for `stack` and
`distill` (both train and val splits), removing HumanEval/MBPP verbatim matches
before FIM and sharding. Pass `--no-drop-contaminated` to disable explicitly.

SEPARATOR HYGIENE. All renderers neutralize special-token surfaces that occur
inside document text. A `tokenizers` AddedToken is matched by surface at encode
time no matter what `add_special_tokens` is set to, so a crawled page whose body
contains a literal special surface would otherwise forge a boundary or control
token. Neutralizing costs nothing and removes the whole class. U+0000 is
stripped for the same reason: it is the shard's document separator.

Usage (from the repo root):
    tools/hfcorpus/.venv/bin/python tools/hfcorpus/extract.py stack --split train --out data/text/stack-train
    tools/hfcorpus/.venv/bin/python tools/hfcorpus/extract.py fineweb --split train --out data/text/web-train
    tools/hfcorpus/.venv/bin/python tools/hfcorpus/extract.py distill --split train --out data/text/sft-train
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Reserved surfaces, loaded from the ONE committed record (v3 by default, with
# v2 fallback for legacy reproducibility). extract.py must neutralize exactly
# the set train_tokenizer.py reserves — a surface reserved but not neutralized
# is a forgeable boundary — and two inline copies held equal by a comment is
# how that invariant eventually breaks.
SPECIAL_TOKENS_V3 = REPO / "models/tokenizers/special_tokens_v3.json"
SPECIAL_TOKENS_V2 = REPO / "models/tokenizers/special_tokens.json"


def load_special_surfaces(version: int = 3) -> list[str]:
    """Load reserved token surfaces from the committed single source of truth."""
    path = SPECIAL_TOKENS_V3 if (version >= 3 and SPECIAL_TOKENS_V3.exists()) else SPECIAL_TOKENS_V2
    return json.loads(path.read_text())["surfaces"]


SPECIALS: list[str] = load_special_surfaces(3)

# Structural markers emitted by the renderers (never listed inline together).
FIM_PREFIX = "<|fim_prefix|>"
FIM_MIDDLE = "<|fim_middle|>"
FIM_SUFFIX = "<|fim_suffix|>"
REPO_NAME = "<|repo_name|>"
FILE_SEP = "<|file_sep|>"
THINK_START = "<|think|>"
THINK_END = "</think>"


def _build_neutralize_map(surfaces: list[str]) -> tuple[dict[str, str], tuple[str, ...]]:
    # U+2063 INVISIBLE SEPARATOR breaks the surface match while keeping the text
    # visually and semantically intact, so a page discussing these tokens still
    # reads correctly to the model instead of being deleted or mangled.
    mapping = {s: s[:2] + "\u2063" + s[2:] for s in surfaces if len(s) >= 2}
    # Guard on all distinct 2-char prefixes (covers both `<|` and `</` for `</think>`).
    prefixes = tuple(sorted({s[:2] for s in mapping}))
    return mapping, prefixes


_NEUTRALIZE, _SPECIAL_PREFIXES = _build_neutralize_map(SPECIALS)


def sanitize(
    text: str,
    neutralize_map: dict[str, str] | None = None,
    prefixes: tuple[str, ...] | None = None,
) -> str:
    """Strip the document separator and defuse special-token surfaces."""
    if "\x00" in text:
        text = text.replace("\x00", "")
    nmap = _NEUTRALIZE if neutralize_map is None else neutralize_map
    pfx = _SPECIAL_PREFIXES if prefixes is None else prefixes
    if any(p in text for p in pfx):
        for surface, safe in nmap.items():
            if surface in text:
                text = text.replace(surface, safe)
    return text


def find_fim_editable_spans(doc: str, min_span_chars: int = 4) -> list[tuple[int, int]]:
    """Return `(start, end)` character spans safe to split for FIM.

    Never cuts inside `<|repo_name|>...\\n` or `<|file_sep|>...\\n` headers so
    structural special tokens cannot be sliced in half.
    """
    if FILE_SEP not in doc:
        start = 0
        if doc.startswith(REPO_NAME):
            nl = doc.find("\n")
            if nl == -1:
                return []
            start = nl + 1
        return [(start, len(doc))] if (len(doc) - start) >= min_span_chars else []

    positions: list[int] = []
    idx = 0
    while True:
        pos = doc.find(FILE_SEP, idx)
        if pos == -1:
            break
        positions.append(pos)
        idx = pos + len(FILE_SEP)

    spans: list[tuple[int, int]] = []
    for i, pos in enumerate(positions):
        end = positions[i + 1] if (i + 1) < len(positions) else len(doc)
        nl = doc.find("\n", pos, end)
        if nl == -1:
            continue
        body_start = nl + 1
        if end - body_start >= min_span_chars:
            spans.append((body_start, end))
    return spans


def apply_fim(
    doc: str,
    rng: random.Random,
    fim_rate: float = 0.5,
    spm_ratio: float = 0.5,
    min_chars: int = 16,
) -> tuple[str, str | None]:
    """Deterministically apply document-level PSM or SPM FIM transformation.

    Returns `(transformed_doc, mode)` where `mode` is `"psm"`, `"spm"`, or
    `None` when the document is left unchanged.

    Formats (exact character-level roundtrip via `invert_fim`):
      PSM: `<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>{middle}`
      SPM: `<|fim_prefix|><|fim_suffix|>{suffix}<|fim_middle|>{prefix}{middle}`
    """
    if fim_rate <= 0.0 or len(doc) < min_chars:
        return doc, None
    if rng.random() >= fim_rate:
        return doc, None
    spans = find_fim_editable_spans(doc)
    if not spans:
        return doc, None
    span_start, span_end = rng.choice(spans)
    a, b = sorted(rng.sample(range(span_start, span_end + 1), 2))
    prefix = doc[:a]
    middle = doc[a:b]
    suffix = doc[b:]
    if rng.random() < spm_ratio:
        return f"{FIM_PREFIX}{FIM_SUFFIX}{suffix}{FIM_MIDDLE}{prefix}{middle}", "spm"
    return f"{FIM_PREFIX}{prefix}{FIM_SUFFIX}{suffix}{FIM_MIDDLE}{middle}", "psm"


def invert_fim(doc: str) -> tuple[str, str | None]:
    """Reconstruct the original document from a PSM or SPM FIM document.

    Both PSM (`P`, `S`, `M`) and SPM (`""`, `S`, `P + M`) invert identically via
    `prefix_slot + middle_slot + suffix_slot == P + M + S`.
    """
    if not doc.startswith(FIM_PREFIX):
        return doc, None
    rest = doc[len(FIM_PREFIX) :]
    if FIM_SUFFIX not in rest:
        raise ValueError("malformed FIM document: missing fim_suffix marker")
    pre_slot, after_suf = rest.split(FIM_SUFFIX, 1)
    if FIM_MIDDLE not in after_suf:
        raise ValueError("malformed FIM document: missing fim_middle marker")
    suf_slot, mid_slot = after_suf.split(FIM_MIDDLE, 1)
    mode = "spm" if pre_slot == "" else "psm"
    return pre_slot + mid_slot + suf_slot, mode


def default_drop_contaminated(source: str, split: str) -> bool:
    """Default decontamination policy for v3: drop contaminated docs on stack & distill."""
    return source in ("stack", "distill")


def default_fim_rate(source: str, split: str) -> float:
    """Default FIM probability: 0.5 on code/stack train/all, 0.0 on web/sft/val."""
    if source in ("stack", "code") and split != "val":
        return 0.5
    return 0.0


class ShardWriter:
    """Writes NUL-separated documents into size-bounded shard files."""

    def __init__(
        self,
        out_dir: Path,
        prefix: str,
        target_bytes: int,
        contamination_lines: set | None = None,
        fim_rate: float = 0.0,
        fim_spm_ratio: float = 0.5,
        fim_seed: int = 1337,
    ) -> None:
        self.out_dir = out_dir
        self.prefix = prefix
        self.target = target_bytes
        # --drop-contaminated: the benchmark line set; the rule itself is
        # decontaminate.doc_is_contaminated (ONE copy, so the dropping
        # filter and the verifying scan cannot disagree).
        self.contamination_lines = contamination_lines
        self.contaminated_dropped = 0
        self.fim_rate = fim_rate
        self.fim_spm_ratio = fim_spm_ratio
        self.fim_rng = random.Random(fim_seed)
        self.fim_psm_docs = 0
        self.fim_spm_docs = 0
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.index = 0
        self.fh = None
        self.written = 0
        self.docs_in_shard = 0
        self.digest = None
        self.shards: list[dict] = []
        self.total_bytes = 0
        self.total_docs = 0

    def _open(self) -> None:
        path = self.out_dir / f"{self.prefix}-{self.index:05d}.txt"
        self.fh = path.open("wb")
        self.path = path
        self.written = 0
        self.docs_in_shard = 0
        self.digest = hashlib.sha256()

    def _close(self) -> None:
        if self.fh is None:
            return
        self.fh.close()
        self.shards.append(
            {
                "file": self.path.name,
                "bytes": self.written,
                "documents": self.docs_in_shard,
                "sha256": self.digest.hexdigest(),
            }
        )
        print(
            f"[shard] {self.path.name}: {self.written / 1e9:.3f} GB, "
            f"{self.docs_in_shard:,} docs",
            flush=True,
        )
        self.index += 1
        self.fh = None

    def add(self, text: str) -> None:
        # Decontaminate BEFORE FIM so a mid-line FIM split can never hide a
        # verbatim benchmark line.
        if self.contamination_lines is not None:
            from decontaminate import doc_is_contaminated

            bad, _ = doc_is_contaminated(text, self.contamination_lines)
            if bad:
                self.contaminated_dropped += 1
                return
        if self.fim_rate > 0.0:
            text, mode = apply_fim(
                text,
                self.fim_rng,
                fim_rate=self.fim_rate,
                spm_ratio=self.fim_spm_ratio,
            )
            if mode == "psm":
                self.fim_psm_docs += 1
            elif mode == "spm":
                self.fim_spm_docs += 1
        if self.fh is None:
            self._open()
        blob = text.encode("utf-8")
        # The separator precedes every document but the first in a shard, so a
        # shard never opens or closes with an empty document.
        if self.docs_in_shard:
            blob = b"\x00" + blob
        self.fh.write(blob)
        self.digest.update(blob)
        self.written += len(blob)
        self.docs_in_shard += 1
        self.total_bytes += len(blob)
        self.total_docs += 1
        if self.written >= self.target:
            self._close()

    def finish(self) -> None:
        self._close()


def render_distill(
    messages_json: str,
    tools_json: str | None,
    *,
    use_think_tags: bool = True,
    neutralize_map: dict[str, str] | None = None,
    prefixes: tuple[str, ...] | None = None,
) -> str | None:
    """Render one trace as ChatML, or None if it carries no usable turns."""
    try:
        messages = json.loads(messages_json)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(messages, list) or not messages:
        return None

    def clean(s: str) -> str:
        return sanitize(s, neutralize_map=neutralize_map, prefixes=prefixes)

    parts: list[str] = []

    if tools_json:
        try:
            tools = json.loads(tools_json)
        except (json.JSONDecodeError, TypeError):
            tools = None
        if tools:
            body = clean(json.dumps(tools, ensure_ascii=False, separators=(",", ":")))
            parts.append(f"<|im_start|>system\n<|tool_call|>{body}<|im_end|>\n")

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = clean(str(msg.get("role") or "user"))
        segments: list[str] = []

        reasoning = msg.get("reasoning_content")
        if reasoning:
            cleaned_reasoning = clean(str(reasoning))
            if use_think_tags:
                segments.append(f"{THINK_START}{cleaned_reasoning}{THINK_END}")
            else:
                segments.append(cleaned_reasoning)

        content = msg.get("content")
        if content:
            body = clean(str(content))
            # Mark a tool's return where it is emitted, so the model can tell an
            # observation from something it generated itself. Marking
            # `segments[-1]` after the fact would tag whichever segment happened
            # to land last -- the tool_call below, on any turn that has one.
            segments.append(f"<|tool_result|>{body}" if role == "tool" else body)

        calls = msg.get("tool_calls")
        if calls:
            body = clean(json.dumps(calls, ensure_ascii=False, separators=(",", ":")))
            segments.append(f"<|tool_call|>{body}")

        if not segments:
            continue
        parts.append(f"<|im_start|>{role}\n" + "\n".join(segments) + "<|im_end|>\n")

    if len(parts) < 2:
        return None
    return "".join(parts)


def iter_parquet(files: list[Path], columns: list[str]):
    """Yield row dicts in file-then-row order, one row group at a time."""
    import pyarrow.parquet as pq

    for f in files:
        pf = pq.ParquetFile(f)
        for group in range(pf.num_row_groups):
            table = pf.read_row_group(group, columns=columns)
            cols = {c: table[c].to_pylist() for c in columns}
            for i in range(table.num_rows):
                yield {c: cols[c][i] for c in columns}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["fineweb", "distill", "code", "stack"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard-bytes", type=int, default=1_000_000_000)
    ap.add_argument(
        "--stride",
        type=int,
        default=1,
        help="keep every Nth document; used to build a bounded tokenizer sample",
    )
    ap.add_argument("--max-bytes", type=int, default=0, help="0 = no cap")
    ap.add_argument(
        "--drop-contaminated",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="drop documents matching the benchmark line set "
        "(decontaminate.doc_is_contaminated). Defaults to ON for stack & distill "
        "in v3; pass --no-drop-contaminated to disable.",
    )
    ap.add_argument(
        "--fim-rate",
        type=float,
        default=None,
        help="probability of applying document-level FIM to each code document "
        "(default: 0.5 for stack/code train/all, 0.0 for fineweb/distill/val)",
    )
    ap.add_argument(
        "--fim-spm-ratio",
        type=float,
        default=0.5,
        help="fraction of FIM documents formatted as SPM vs PSM (default: 0.5)",
    )
    ap.add_argument(
        "--fim-seed",
        type=int,
        default=1337,
        help="PRNG seed for deterministic FIM sampling (default: 1337)",
    )
    ap.add_argument(
        "--tokenizer-version",
        type=int,
        choices=[2, 3],
        default=3,
        help="special-token vocabulary version for sanitization & rendering (default: 3)",
    )
    ap.add_argument("--min-chars", type=int, default=1, help="drop shorter documents")
    ap.add_argument(
        "--max-doc-bytes",
        type=int,
        default=4_000_000,
        help="stack: start a new document once a repository passes this "
        "size. The cut is BETWEEN files, never inside one, so a single "
        "file larger than this still yields one larger document",
    )
    ap.add_argument(
        "--split",
        choices=["train", "val", "all"],
        default="all",
        help="fineweb: val is the last parquet file, train is the rest; "
        "distill: selects the split's own parquet files by name",
    )
    args = ap.parse_args()

    specials = load_special_surfaces(args.tokenizer_version)
    neutralize_map, prefixes = _build_neutralize_map(specials)

    def clean(text: str) -> str:
        return sanitize(text, neutralize_map=neutralize_map, prefixes=prefixes)

    drop_contaminated = (
        default_drop_contaminated(args.source, args.split)
        if args.drop_contaminated is None
        else args.drop_contaminated
    )
    fim_rate = (
        default_fim_rate(args.source, args.split)
        if args.fim_rate is None
        else args.fim_rate
    )
    if args.tokenizer_version < 3 and fim_rate > 0.0:
        raise SystemExit("--fim-rate > 0 requires --tokenizer-version 3 (v2 has no FIM tokens)")

    contamination_lines = None
    if drop_contaminated:
        from decontaminate import benchmark_lines

        _, contamination_lines = benchmark_lines()
        print(
            f"[extract] --drop-contaminated armed: "
            f"{len(contamination_lines)} benchmark lines",
            flush=True,
        )

    out = args.out if args.out.is_absolute() else REPO / args.out

    if args.source == "code":
        src = REPO / "data/tokcorpus/combined_train.txt"
        if not src.exists():
            print(f"missing {src}", file=sys.stderr)
            return 1
        writer = ShardWriter(
            out,
            "code",
            args.shard_bytes,
            contamination_lines,
            fim_rate=fim_rate,
            fim_spm_ratio=args.fim_spm_ratio,
            fim_seed=args.fim_seed,
        )
        docs = src.read_text(encoding="utf-8", errors="replace").split("\x00")
        kept = 0
        for i, doc in enumerate(docs):
            if args.stride > 1 and i % args.stride:
                continue
            doc = clean(doc)
            if len(doc) < args.min_chars:
                continue
            writer.add(doc)
            kept += 1
        writer.finish()
        (out / "manifest.json").write_text(
            json.dumps(
                {
                    "source": "code",
                    "input": str(src.relative_to(REPO)),
                    "tokenizer_version": args.tokenizer_version,
                    "rows_seen": len(docs),
                    "documents": writer.total_docs,
                    "bytes": writer.total_bytes,
                    "contaminated_dropped": writer.contaminated_dropped,
                    "drop_contaminated_armed": drop_contaminated,
                    "fim_rate": fim_rate,
                    "fim_spm_ratio": args.fim_spm_ratio,
                    "fim_seed": args.fim_seed,
                    "fim_psm_docs": writer.fim_psm_docs,
                    "fim_spm_docs": writer.fim_spm_docs,
                    "specials_neutralized": specials,
                    "shards": writer.shards,
                },
                indent=2,
            )
        )
        print(
            f"[extract] {kept:,} documents ({writer.fim_psm_docs:,} PSM, "
            f"{writer.fim_spm_docs:,} SPM), {writer.total_bytes / 1e9:.3f} GB -> {out}"
        )
        return 0

    if args.source == "stack":
        # val reads the SEPARATE stack-val dir (a shard off the training
        # stride, fetched by fetch.py --only stack-val) so the split is
        # repository-disjoint by construction — and verifiably so:
        # verify.py intersects the repo_id columns of both dirs.
        subdir = "stack-val" if args.split == "val" else "stack"
        src = REPO / f"data/hf/{subdir}/data"
        files = sorted(src.glob("*.parquet"))
        if not files:
            hint = "--only stack-val" if args.split == "val" else "--only stack"
            print(f"no parquet under {src} — run fetch.py {hint}", file=sys.stderr)
            return 1
        print(f"[extract] stack: {len(files)} parquet files from {src}", flush=True)
        writer = ShardWriter(
            out,
            "stack",
            args.shard_bytes,
            contamination_lines,
            fim_rate=fim_rate,
            fim_spm_ratio=args.fim_spm_ratio,
            fim_seed=args.fim_seed,
        )
        seen = kept = skipped = 0
        for row in iter_parquet(files, ["repo_path", "files"]):
            seen += 1
            if args.stride > 1 and (seen - 1) % args.stride:
                continue
            repo_header = ""
            if args.tokenizer_version >= 3 and row.get("repo_path"):
                repo_header = f"{REPO_NAME}{clean(str(row['repo_path']))}\n"
            buf: list[str] = [repo_header] if repo_header else []
            size = len(repo_header)
            emitted = False
            for f in row["files"] or ():
                content = f.get("content")
                if not content:
                    continue
                piece = (
                    f"{FILE_SEP}{clean(str(f.get('file_path') or ''))}\n"
                    f"{clean(str(content))}"
                )
                buf.append(piece)
                size += len(piece)
                if size >= args.max_doc_bytes:
                    writer.add("".join(buf))
                    kept += 1
                    emitted = True
                    buf = [repo_header] if repo_header else []
                    size = len(repo_header)
                    # Check the cap HERE too, not only per repository. One
                    # monorepo can emit hundreds of documents, and a per-repo
                    # check let a 700 MB request overshoot to 1.19 GB.
                    if args.max_bytes and writer.total_bytes >= args.max_bytes:
                        break
            has_files = len(buf) > (1 if repo_header else 0)
            if has_files and size >= args.min_chars and not (
                args.max_bytes and writer.total_bytes >= args.max_bytes
            ):
                writer.add("".join(buf))
                kept += 1
                emitted = True
            if not emitted:
                skipped += 1
            if args.max_bytes and writer.total_bytes >= args.max_bytes:
                print(f"[extract] hit --max-bytes at {writer.total_bytes:,}", flush=True)
                break
            if kept and kept % 200_000 == 0:
                print(
                    f"[extract] {kept:,} docs / {seen:,} repos, "
                    f"{writer.total_bytes / 1e9:.2f} GB",
                    flush=True,
                )
        writer.finish()
        (out / "manifest.json").write_text(
            json.dumps(
                {
                    "source": "stack",
                    "split": args.split,
                    "tokenizer_version": args.tokenizer_version,
                    "parquet_files": [f.name for f in files],
                    "stride": args.stride,
                    "max_bytes": args.max_bytes,
                    "max_doc_bytes": args.max_doc_bytes,
                    "rows_seen": seen,
                    "documents": writer.total_docs,
                    "skipped": skipped,
                    "bytes": writer.total_bytes,
                    "contaminated_dropped": writer.contaminated_dropped,
                    "drop_contaminated_armed": drop_contaminated,
                    "fim_rate": fim_rate,
                    "fim_spm_ratio": args.fim_spm_ratio,
                    "fim_seed": args.fim_seed,
                    "fim_psm_docs": writer.fim_psm_docs,
                    "fim_spm_docs": writer.fim_spm_docs,
                    "specials_neutralized": specials,
                    "shards": writer.shards,
                },
                indent=2,
            )
        )
        print(
            f"[extract] {writer.total_docs:,} documents ({writer.fim_psm_docs:,} PSM, "
            f"{writer.fim_spm_docs:,} SPM) from {seen:,} repos, "
            f"{writer.total_bytes / 1e9:.2f} GB in {len(writer.shards)} shards -> {out}",
            flush=True,
        )
        return 0

    if args.source == "fineweb":
        src = REPO / "data/hf/fineweb/sample/10BT"
        files = sorted(src.glob("*.parquet"))
        # FineWeb's sample-10BT has no split of its own, so the split is cut at
        # FILE granularity: the last shard is held out whole.
        if args.split == "train":
            files = files[:-1]
        elif args.split == "val":
            files = files[-1:]
        columns = ["text"]
        prefix = "web"
    else:
        src = REPO / "data/hf/distill/data/canonical"
        # -of-00006 is the current export (52,205 train rows, matching the card's
        # 52,205/2,872/2,860 = 57,937). A stale -of-00005 series sits in the same
        # directory; globbing `train-*` would concatenate both and duplicate
        # 41,682 traces. Name the series explicitly.
        files = sorted(src.glob("train-*-of-00006.parquet"))
        files += sorted(src.glob("validation-*.parquet"))
        files += sorted(src.glob("test-*.parquet"))
        columns = ["messages_json", "tools_json"]
        prefix = "sft"
        if args.split == "train":
            files = sorted(src.glob("train-*-of-00006.parquet"))
        elif args.split == "val":
            files = sorted(src.glob("validation-*.parquet"))

    if not files:
        print(f"no parquet under {src} — run fetch.py first", file=sys.stderr)
        return 1

    print(f"[extract] {args.source}: {len(files)} parquet files from {src}", flush=True)

    writer = ShardWriter(out, prefix, args.shard_bytes, contamination_lines)
    seen = 0
    kept = 0
    skipped = 0

    for row in iter_parquet(files, columns):
        seen += 1
        if args.stride > 1 and (seen - 1) % args.stride:
            continue
        if args.source == "fineweb":
            text = row["text"]
            text = clean(text) if text else ""
        else:
            text = render_distill(
                row["messages_json"],
                row.get("tools_json"),
                use_think_tags=(args.tokenizer_version >= 3),
                neutralize_map=neutralize_map,
                prefixes=prefixes,
            )
            if text is None:
                skipped += 1
                continue
        if len(text) < args.min_chars:
            skipped += 1
            continue
        writer.add(text)
        kept += 1
        if args.max_bytes and writer.total_bytes >= args.max_bytes:
            print(f"[extract] hit --max-bytes at {writer.total_bytes:,}", flush=True)
            break
        if kept % 500_000 == 0:
            print(
                f"[extract] {kept:,} kept / {seen:,} seen, "
                f"{writer.total_bytes / 1e9:.2f} GB",
                flush=True,
            )

    writer.finish()

    manifest = {
        "source": args.source,
        "split": args.split,
        "tokenizer_version": args.tokenizer_version,
        "parquet_files": [f.name for f in files],
        "stride": args.stride,
        "max_bytes": args.max_bytes,
        "rows_seen": seen,
        "documents": writer.total_docs,
        "skipped": skipped,
        "bytes": writer.total_bytes,
        "contaminated_dropped": writer.contaminated_dropped,
        "drop_contaminated_armed": drop_contaminated,
        "fim_rate": 0.0,
        "specials_neutralized": specials,
        "shards": writer.shards,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"[extract] {writer.total_docs:,} documents, {writer.total_bytes / 1e9:.2f} GB "
        f"in {len(writer.shards)} shards -> {out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
