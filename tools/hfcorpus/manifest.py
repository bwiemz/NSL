#!/usr/bin/env python3
"""Assemble and check committed corpus manifests (v3 default, v2 legacy).

The bins under `data/tokens/v3/` (v3) and `data/tokens/mix/` (v2) are local
artifacts that are never committed. What IS committed must therefore be enough
to (a) verify local copies byte-for-byte, (b) rebuild corpora from sources,
(c) refuse a silent tokenizer swap, and (d) pin Tokenizer v3 hygiene invariants
(exact 32,768 vocab, contiguous tail specials 32752..32767, 0 compound special
merges, max non-special token bytes <= 16, 0 multi-digit tokens).

Usage, from the repo root:
    python3 tools/hfcorpus/manifest.py check [--version 3|2] [--hash-bins]
    python3 tools/hfcorpus/manifest.py build [--version 3|2] [--committed-only]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MANIFEST_V2 = REPO / "models/datasets/CORPUS_MANIFEST_v2.json"
MANIFEST_V3 = REPO / "models/datasets/CORPUS_MANIFEST_v3.json"
MANIFEST = MANIFEST_V3
TOKENIZER_DIR = REPO / "models/tokenizers"
MIX_V2 = REPO / "data/tokens/mix"
MIX_V3 = REPO / "data/tokens/v3"
HF = REPO / "data/hf"

BINS_V2 = [
    "stack_train.bin", "web_train.bin", "sft_train.bin", "nsl_train.bin",
    "web_val.bin", "sft_val.bin", "stack_val.bin", "pretrain_train.bin",
]

BINS_V3 = [
    "stack_train.bin", "web_train.bin", "sft_train.bin", "nsl_train.bin",
    "web_val.bin", "sft_val.bin", "stack_val.bin", "pretrain_train.bin",
    "anneal_train.bin",
]

DATASETS = {
    "stack": {
        "repo": "HuggingFaceCode/stack-v3-train",
        "sample": "20 of 8,192 shards, strided (indices k*409 for k in 0..20)",
        "dedup": "no additional dedup; the 20 shards are disjoint partitions "
                 "of one Spark job, sampled with a stride so the subset is "
                 "not correlated with partition order",
    },
    "stack-val": {
        "repo": "HuggingFaceCode/stack-v3-train",
        "sample": "1 shard off the training stride (index 204), held out "
                  "whole for validation",
        "dedup": "repository-disjoint from stack train by shard partitioning "
                 "AND verified: verify.py intersects the repo_id columns of "
                 "both directories and requires an empty overlap",
    },
    "humaneval": {
        "repo": "openai/openai_humaneval",
        "sample": "the full test split (164 problems)",
        "dedup": "decontamination reference only — never enters any corpus "
                 "bin; train and validation sets are scanned against it "
                 "(see the decontamination record)",
    },
    "mbpp": {
        "repo": "google-research-datasets/mbpp",
        "sample": "full + sanitized configs, all splits",
        "dedup": "decontamination reference only — never enters any corpus "
                 "bin; train and validation sets are scanned against it "
                 "(see the decontamination record)",
    },
    "fineweb": {
        "repo": "HuggingFaceFW/fineweb",
        "sample": "config sample-10BT, all 15 parquet files",
        "dedup": "upstream MinHash-deduplicated by the FineWeb pipeline; "
                 "train/val split cut at parquet-file granularity so the "
                 "held-out file shares no crawl segment with train",
    },
    "distill": {
        "repo": "r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation",
        "sample": "config canonical, the train-*-of-00006 series ONLY",
        "dedup": "REQUIRED: the repo ships two overlapping shard series in "
                 "one directory (train-*-of-00005 AND -of-00006); the "
                 "default glob concatenates both and duplicates 41,682 "
                 "traces. Only -of-00006 is read (52,205 + 2,872 + 2,860 "
                 "= 57,937 rows, matching the dataset card)",
    },
    "nsl": {
        "repo": "local: tracked repository code+docs (.rs, .nsl, .py, .md) / data/tokcorpus/combined_train.txt",
        "sample": "curated NSL compiler, runtime, stdlib, models, and docs",
        "dedup": "none (curated local corpus)",
    },
}


MANIFEST_STATUS_SCHEMA_ONLY = "schema-only"
MANIFEST_STATUS_POPULATED = "populated"
REQUIRED_CLEAN_SPLITS_V3 = [
    "stack-train",
    "sft-train",
    "val-stack",
    "val-web",
    "val-sft",
]
DROP_CONTAMINATED_DEFAULT_V3 = ["stack", "distill"]


def _is_hex(value: object, length: int) -> bool:
    return (
        isinstance(value, str)
        and len(value) == length
        and all(c in "0123456789abcdefABCDEF" for c in value)
    )


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while blk := f.read(chunk):
            h.update(blk)
    return h.hexdigest()


def manifest_path(version: int) -> Path:
    return MANIFEST_V3 if version >= 3 else MANIFEST_V2


def hf_revision(dataset_dir: Path) -> str | None:
    """The HF commit actually downloaded, from huggingface_hub's metadata."""
    metas = sorted((dataset_dir / ".cache/huggingface/download").rglob("*.metadata"))
    revs = set()
    for m in metas:
        with m.open() as f:
            revs.add(f.readline().strip())
    if not revs:
        return None
    if len(revs) > 1:
        raise SystemExit(
            f"{dataset_dir.name}: {len(revs)} distinct revisions in download "
            f"metadata ({sorted(revs)}) — the local copy is a MIX of commits "
            "and cannot be manifested as one revision. Re-fetch."
        )
    return revs.pop()


def build_v3_committed_dict(
    bins: dict | None = None,
    decontamination: dict | None = None,
    manifest_status: str | None = None,
) -> dict:
    """Assemble the v3 corpus manifest dictionary from committed tokenizer artifacts."""
    from train_tokenizer import verify_tokenizer_hygiene

    tok_rel = "models/tokenizers/nsl_code_v3_v32768.json"
    sp_rel = "models/tokenizers/special_tokens_v3.json"
    tok_path = REPO / tok_rel
    sp_path = REPO / sp_rel

    specials = json.loads(sp_path.read_text(encoding="utf-8"))
    hygiene = verify_tokenizer_hygiene(
        tok_path,
        specials["surfaces"],
        vocab_size=32768,
        max_token_bytes=16,
        single_digit=True,
    )

    tokenizers = {
        tok_rel: sha256_file(tok_path),
        sp_rel: sha256_file(sp_path),
    }

    sources = {}
    for name, info in DATASETS.items():
        entry = dict(info)
        d = HF / name
        if d.is_dir():
            rev = hf_revision(d)
            if rev:
                entry["revision"] = rev
            parquet = sorted(q.relative_to(d).as_posix() for q in d.rglob("*.parquet"))
            if parquet:
                entry["files"] = parquet
        sources[name] = entry

    if decontamination is None:
        from decontaminate import METHOD

        decontamination = {
            "method": METHOD,
            "drop_contaminated_default_for": list(DROP_CONTAMINATED_DEFAULT_V3),
            "required_clean_splits": list(REQUIRED_CLEAN_SPLITS_V3),
            "benchmarks": {"humaneval": 1981, "mbpp": 5288},
            "status": "schema-committed; run tools/hfcorpus/decontaminate.py and manifest.py build --version 3 after full v3 extraction",
            "sets": {},
        }
    else:
        decon_copy = dict(decontamination)
        decon_copy.setdefault(
            "drop_contaminated_default_for", list(DROP_CONTAMINATED_DEFAULT_V3)
        )
        decon_copy.setdefault(
            "required_clean_splits", list(REQUIRED_CLEAN_SPLITS_V3)
        )
        if decon_copy.get("sets"):
            decon_copy.setdefault("status", "verified")
        decontamination = decon_copy

    if manifest_status is None:
        manifest_status = (
            MANIFEST_STATUS_POPULATED
            if (bins and decontamination.get("sets"))
            else MANIFEST_STATUS_SCHEMA_ONLY
        )

    return {
        "_comment": (
            "Committed identity and schema of the v3 pretraining & SFT corpus "
            "(Tokenizer v3: 32,768 vocab, 16 contiguous tail-reserved specials "
            "32752..32767, code pretokenizer, max_token_bytes=16, document-level "
            "PSM/SPM FIM, default train+val decontamination, assistant-only SFT "
            "loss masking). Regenerate after full local corpus build with "
            "`python3 tools/hfcorpus/manifest.py build --version 3`; verify with "
            "`python3 tools/hfcorpus/manifest.py check --version 3`."
        ),
        "version": 3,
        "manifest_status": manifest_status,
        "format": (
            "little-endian u16 token ids, no header (load_mmap(path, 3)); "
            "optional parallel SFT labels as little-endian i32 (-100 masked)"
        ),
        "tokenizer_of_record": tok_rel,
        "special_tokens_file": sp_rel,
        "tokenizers_sha256": tokenizers,
        "tokenizer_hygiene": {
            "pretokenizer": "code",
            "vocab_size": hygiene["vocab_size"],
            "learned_vocab_size": hygiene["learned_vocab_size"],
            "special_token_count": hygiene["special_token_count"],
            "special_id_range": hygiene["special_id_range"],
            "max_token_bytes_cap": 16,
            "max_non_special_token_bytes": hygiene["max_non_special_token_bytes"],
            "compound_special_merges": hygiene["compound_special_merges"],
            "multi_digit_tokens": hygiene["multi_digit_tokens"],
            "merges": hygiene["merges"],
        },
        "reserved": {
            "surfaces": specials["surfaces"],
            "ids": specials["ids"],
        },
        "fim": {
            "enabled_sources": ["stack", "code"],
            "default_fim_rate": 0.5,
            "default_fim_spm_ratio": 0.5,
            "default_seed": 1337,
            "formats": {
                "psm": "<|fim_prefix|>P<|fim_suffix|>S<|fim_middle|>M",
                "spm": "<|fim_prefix|><|fim_suffix|>S<|fim_middle|>PM",
            },
        },
        "mixture_presets": {
            "placement_default": "token",
            "base": {
                "stack_fim": 0.60,
                "fineweb": 0.35,
                "nsl_and_math": 0.05,
            },
            "anneal": {
                "stack_fim": 0.50,
                "sft": 0.30,
                "nsl_and_math": 0.20,
            },
        },
        "sft_loss_masking": {
            "enabled": True,
            "dtype": "i32",
            "ignore_index": -100,
            "masked_roles": ["system", "user", "tool"],
            "supervised_roles": ["assistant"],
            "supervise_im_end": True,
        },
        "sources": sources,
        "bins": bins if bins is not None else {},
        "decontamination": decontamination,
    }


def build(
    version: int = 3,
    committed_only: bool = False,
    *,
    out_path_override: Path | None = None,
    mix_dir_override: Path | None = None,
    decon_path_override: Path | None = None,
) -> int:
    out_path = out_path_override if out_path_override is not None else manifest_path(version)
    mix_dir = mix_dir_override if mix_dir_override is not None else (MIX_V3 if version >= 3 else MIX_V2)

    if version >= 3 and committed_only:
        man = build_v3_committed_dict(manifest_status=MANIFEST_STATUS_SCHEMA_ONLY)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n")
        try:
            shown = str(out_path.relative_to(REPO))
        except ValueError:
            shown = str(out_path)
        print(f"wrote {shown} (committed-only v3 schema + tokenizer pins)")
        return 0

    bin_list = BINS_V3 if version >= 3 else BINS_V2
    bins = {}
    for b in bin_list:
        mf = mix_dir / f"{Path(b).stem}.manifest.json"
        if not mf.exists():
            print(f"build: missing per-bin manifest {mf}", file=sys.stderr)
            return 1
        if not (mix_dir / b).exists():
            print(f"build: {mf.name} exists but {b} does not — stale sidecar", file=sys.stderr)
            return 1
        m = json.loads(mf.read_text())
        entry = {"sha256": m["sha256"], "tokens": m["tokens"]}
        for k in (
            "bytes_per_token",
            "max_token_id",
            "composition",
            "repetition",
            "seed",
            "placement",
            "preset",
            "sft_labels",
        ):
            if k in m:
                entry[k] = m[k]
        bins[b] = entry

    unexpected = sorted(
        p.name
        for p in mix_dir.glob("*.bin")
        if p.name not in bin_list and not p.name.endswith("_labels.bin")
    )
    if unexpected:
        print(f"build: unexpected bins in {mix_dir}: {unexpected}", file=sys.stderr)
        return 1

    decon_path = decon_path_override if decon_path_override is not None else (REPO / "data/text/decontamination.json")
    if not decon_path.exists():
        print(
            f"build: no decontamination report at {decon_path} — "
            "run tools/hfcorpus/decontaminate.py first",
            file=sys.stderr,
        )
        return 1
    decon_raw = json.loads(decon_path.read_text())
    for set_name, entry in decon_raw["sets"].items():
        em = REPO / "data/text" / set_name / "manifest.json"
        if not em.exists():
            continue
        extracted = json.loads(em.read_text()).get("documents")
        if extracted is not None and extracted != entry["documents"]:
            print(
                f"build: decontamination report scanned {entry['documents']} "
                f"documents of {set_name} but the extraction now has "
                f"{extracted} — re-run decontaminate.py",
                file=sys.stderr,
            )
            return 1
    decontamination = {
        "method": decon_raw["method"],
        "benchmarks": decon_raw["benchmarks"],
        "benchmark_line_count": decon_raw["benchmark_line_count"],
        **({"coverage": decon_raw["coverage"]} if "coverage" in decon_raw else {}),
        "sets": {
            name: {
                "documents": e["documents"],
                "contaminated_documents": e["contaminated_documents"],
            }
            for name, e in decon_raw["sets"].items()
        },
    }

    if version >= 3:
        for split in REQUIRED_CLEAN_SPLITS_V3:
            entry = decontamination["sets"].get(split)
            if entry is None:
                print(
                    f"build: v3 decontamination report missing required clean split '{split}'",
                    file=sys.stderr,
                )
                return 1
            if entry.get("contaminated_documents", 0) != 0:
                print(
                    f"build: v3 required clean split '{split}' has "
                    f"{entry['contaminated_documents']} contaminated document(s)",
                    file=sys.stderr,
                )
                return 1
        decontamination = {
            "method": decontamination["method"],
            "drop_contaminated_default_for": list(DROP_CONTAMINATED_DEFAULT_V3),
            "required_clean_splits": list(REQUIRED_CLEAN_SPLITS_V3),
            "benchmarks": decontamination["benchmarks"],
            "benchmark_line_count": decontamination["benchmark_line_count"],
            **({"coverage": decontamination["coverage"]} if "coverage" in decontamination else {}),
            "status": "verified",
            "sets": decontamination["sets"],
        }
        man = build_v3_committed_dict(
            bins=bins,
            decontamination=decontamination,
            manifest_status=MANIFEST_STATUS_POPULATED,
        )
    else:
        tokenizers = {}
        for name in (
            "nsl_code_v1_t40960_v49152.json",
            "nsl_mix_v2_t40960_v49152.json",
            "special_tokens.json",
        ):
            p = TOKENIZER_DIR / name
            if p.exists():
                tokenizers[f"models/tokenizers/{name}"] = sha256_file(p)
        specials = json.loads((TOKENIZER_DIR / "special_tokens.json").read_text())
        sources = {}
        for name, info in DATASETS.items():
            entry = dict(info)
            d = HF / name
            if d.is_dir():
                rev = hf_revision(d)
                if rev:
                    entry["revision"] = rev
                parquet = sorted(q.relative_to(d).as_posix() for q in d.rglob("*.parquet"))
                if parquet:
                    entry["files"] = parquet
            sources[name] = entry
        man = {
            "_comment": (
                "Committed identity of the v2 pretraining corpus. The bins "
                "are local-only; this is what makes them checkable and "
                "rebuildable. Regenerate with tools/hfcorpus/manifest.py "
                "build --version 2; verify with check --version 2."
            ),
            "format": "little-endian u16 token ids, no header (load_mmap(path, 3))",
            "tokenizer_of_record": "models/tokenizers/nsl_mix_v2_t40960_v49152.json",
            "tokenizers_sha256": tokenizers,
            "reserved": {"surfaces": specials["surfaces"], "ids": specials["ids"]},
            "sources": sources,
            "bins": bins,
            "decontamination": decontamination,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n")
    try:
        shown = str(out_path.relative_to(REPO))
    except ValueError:
        shown = str(out_path)
    print(
        f"wrote {shown}: {len(bins)} bins, "
        f"{len(man['tokenizers_sha256'])} tokenizer hashes, {len(man['sources'])} sources"
    )
    return 0


def fail(msgs: list[str], msg: str) -> None:
    print(f"  FAIL  {msg}")
    msgs.append(msg)


def _resolve_sft_labels_path(label_output: str, mix_dir: Path, mix_dir_overridden: bool) -> Path:
    p = Path(label_output)
    if p.is_absolute():
        return p
    if mix_dir_overridden:
        cand = mix_dir / p.name
        if cand.exists():
            return cand
    repo_cand = REPO / p
    if repo_cand.exists():
        return repo_cand
    return mix_dir / p.name


def _validate_populated_records(
    man: dict,
    version: int,
    bad: list[str],
    *,
    hash_bins: bool,
    mix_dir: Path,
    mix_dir_overridden: bool,
) -> None:
    expected_bins = BINS_V3 if version >= 3 else BINS_V2
    if version >= 3:
        status = man.get("manifest_status")
        if status != MANIFEST_STATUS_POPULATED:
            fail(
                bad,
                f"v3 manifest_status is {status!r} (expected {MANIFEST_STATUS_POPULATED!r}); "
                "run full v3 corpus build + `manifest.py build --version 3`",
            )

    bins = man.get("bins")
    if not isinstance(bins, dict) or not bins:
        fail(
            bad,
            f"bins is empty — expected all {len(expected_bins)} v{version} dataset bins with sha256 hashes",
        )
        bins = {}
    else:
        missing_bins = [b for b in expected_bins if b not in bins]
        if missing_bins:
            fail(bad, f"bins missing required v{version} entries: {', '.join(missing_bins)}")

    for b, entry in bins.items():
        if not isinstance(entry, dict):
            fail(bad, f"{b}: bin entry is not an object")
            continue
        sha = entry.get("sha256")
        if not _is_hex(sha, 64):
            fail(bad, f"{b}: sha256 missing or malformed ({sha!r})")
        tokens = entry.get("tokens")
        if not isinstance(tokens, int) or tokens <= 0:
            fail(bad, f"{b}: token count missing or non-positive ({tokens!r})")

        sft_labels = entry.get("sft_labels")
        if version >= 3 and b == "sft_train.bin" and not isinstance(sft_labels, dict):
            fail(bad, "sft_train.bin: v3 manifest missing sft_labels metadata/sha256")
        if sft_labels is not None:
            if not isinstance(sft_labels, dict):
                fail(bad, f"{b}: sft_labels is not an object")
            else:
                lbl_sha = sft_labels.get("sha256")
                lbl_out = sft_labels.get("output")
                if not _is_hex(lbl_sha, 64):
                    fail(bad, f"{b}: sft_labels.sha256 missing or malformed ({lbl_sha!r})")
                if not isinstance(lbl_out, str) or not lbl_out:
                    fail(bad, f"{b}: sft_labels.output missing")

        if hash_bins:
            p = mix_dir / b
            if not p.exists():
                fail(bad, f"{b}: bin missing locally ({p})")
            elif _is_hex(sha, 64):
                got = sha256_file(p)
                if got != sha:
                    fail(bad, f"{b}: sha256 {got[:12]}… != manifest {sha[:12]}…")
                else:
                    print(f"  PASS  {b} ({tokens:,} tokens)")

            if isinstance(sft_labels, dict) and isinstance(sft_labels.get("output"), str) and _is_hex(sft_labels.get("sha256"), 64):
                lp = _resolve_sft_labels_path(sft_labels["output"], mix_dir, mix_dir_overridden)
                if not lp.exists():
                    fail(bad, f"{b}: sft_labels file missing locally ({lp})")
                else:
                    got_lbl = sha256_file(lp)
                    if got_lbl != sft_labels["sha256"]:
                        fail(
                            bad,
                            f"{b}: sft_labels sha256 {got_lbl[:12]}… != manifest {sft_labels['sha256'][:12]}…",
                        )
                    else:
                        print(f"  PASS  {lp.name} (sft_labels hash)")

    sources = man.get("sources")
    if not isinstance(sources, dict) or not sources:
        fail(bad, "sources missing or empty")
    else:
        for name, src in sources.items():
            if not isinstance(src, dict):
                fail(bad, f"sources.{name}: not an object")
                continue
            repo = src.get("repo", "")
            if isinstance(repo, str) and repo.startswith("local:"):
                continue
            rev = src.get("revision")
            if not _is_hex(rev, 40):
                fail(bad, f"sources.{name}: HF revision missing or not 40-char hex ({rev!r})")
            files = src.get("files")
            if not isinstance(files, list) or not files:
                fail(bad, f"sources.{name}: files list missing or empty")
        stack_files = set(sources.get("stack", {}).get("files") or [])
        val_files = set(sources.get("stack-val", {}).get("files") or [])
        overlap = sorted(stack_files & val_files)
        if overlap:
            fail(bad, f"sources.stack and stack-val share files: {overlap}")

    decon = man.get("decontamination")
    if not isinstance(decon, dict):
        fail(bad, "decontamination record missing")
    else:
        sets = decon.get("sets")
        if not isinstance(sets, dict) or not sets:
            fail(bad, "decontamination.sets is empty — run tools/hfcorpus/decontaminate.py")
            sets = {}
        required_clean = (
            decon.get("required_clean_splits") or REQUIRED_CLEAN_SPLITS_V3
            if version >= 3
            else ("val-stack", "val-web", "val-sft")
        )
        for split in required_clean:
            entry = sets.get(split)
            if not isinstance(entry, dict):
                fail(bad, f"decontamination.sets missing required clean split '{split}'")
                continue
            docs = entry.get("documents", 0)
            if not isinstance(docs, int) or docs <= 0:
                fail(bad, f"decontamination.sets.{split}: documents must be > 0 (got {docs!r})")
            if entry.get("contaminated_documents") != 0:
                fail(
                    bad,
                    f"decontamination.sets.{split}: contaminated_documents={entry.get('contaminated_documents')!r} (expected 0)",
                )
        if version < 3:
            for train_split in ("stack-train", "web-train", "sft-train"):
                if train_split not in sets:
                    fail(bad, f"decontamination.sets missing train split '{train_split}'")


def check(
    hash_bins: bool,
    version: int = 3,
    *,
    require_populated: bool = False,
    manifest_override: Path | None = None,
    mix_dir_override: Path | None = None,
) -> int:
    mpath = manifest_override if manifest_override is not None else manifest_path(version)
    if not mpath.exists():
        print(f"check: {mpath} missing — run build first", file=sys.stderr)
        return 1
    man = json.loads(mpath.read_text())
    bad: list[str] = []

    for rel_path, want in man["tokenizers_sha256"].items():
        p = REPO / rel_path
        if not p.exists():
            fail(bad, f"{rel_path}: file missing")
        elif (got := sha256_file(p)) != want:
            fail(bad, f"{rel_path}: sha256 {got[:12]}… != manifest {want[:12]}…")
        else:
            print(f"  PASS  {rel_path} hash")

    tok_path = REPO / man["tokenizer_of_record"]
    tok = json.loads(tok_path.read_text())
    added = {a["content"]: a["id"] for a in tok.get("added_tokens", [])}
    for surface, tid in man["reserved"]["ids"].items():
        if added.get(surface) != tid:
            fail(bad, f"{surface}: tokenizer id {added.get(surface)} != manifest {tid}")

    sp_rel = man.get(
        "special_tokens_file",
        "models/tokenizers/special_tokens_v3.json" if version >= 3 else "models/tokenizers/special_tokens.json",
    )
    sp_record = json.loads((REPO / sp_rel).read_text())
    if sp_record["surfaces"] != man["reserved"]["surfaces"]:
        fail(bad, f"reserved surfaces diverge from {sp_rel}")
    if sp_record["ids"] != man["reserved"]["ids"]:
        fail(bad, f"reserved ids diverge from {sp_rel}")

    if not bad:
        print(f"  PASS  {len(man['reserved']['ids'])} reserved ids match tokenizer & {sp_rel}")

    if version >= 3:
        from train_tokenizer import verify_tokenizer_hygiene

        try:
            hyg = verify_tokenizer_hygiene(
                tok_path,
                man["reserved"]["surfaces"],
                vocab_size=32768,
                max_token_bytes=16,
                single_digit=True,
            )
            print(
                f"  PASS  v3 hygiene: vocab={hyg['vocab_size']}, "
                f"specials={hyg['special_id_range']}, "
                f"max_bytes={hyg['max_non_special_token_bytes']}, "
                f"compound_specials=0, multi_digit=0"
            )
        except ValueError as exc:
            fail(bad, str(exc))

        status = man.get("manifest_status")
        if status not in (MANIFEST_STATUS_SCHEMA_ONLY, MANIFEST_STATUS_POPULATED):
            fail(
                bad,
                f"v3 manifest_status must be {MANIFEST_STATUS_SCHEMA_ONLY!r} or "
                f"{MANIFEST_STATUS_POPULATED!r} (got {status!r})",
            )
        elif status == MANIFEST_STATUS_SCHEMA_ONLY and (
            man.get("bins") or man.get("decontamination", {}).get("sets")
        ):
            fail(
                bad,
                "v3 manifest_status is 'schema-only' but bins or decontamination.sets is non-empty",
            )

    mix_dir = (
        mix_dir_override
        if mix_dir_override is not None
        else (MIX_V3 if version >= 3 else MIX_V2)
    )
    should_check_populated = (
        hash_bins
        or require_populated
        or (
            version >= 3
            and (
                man.get("manifest_status") == MANIFEST_STATUS_POPULATED
                or bool(man.get("bins"))
            )
        )
    )
    if should_check_populated:
        _validate_populated_records(
            man,
            version,
            bad,
            hash_bins=hash_bins,
            mix_dir=mix_dir,
            mix_dir_overridden=mix_dir_override is not None,
        )

    print(f"check: {'FAIL — ' + str(len(bad)) + ' problem(s)' if bad else 'OK'}")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "check"])
    ap.add_argument("--version", type=int, choices=[2, 3], default=3)
    ap.add_argument(
        "--committed-only",
        action="store_true",
        help="build v3 manifest from committed tokenizer files without local bins",
    )
    ap.add_argument(
        "--hash-bins",
        action="store_true",
        help="also re-hash local bins and require populated dataset hashes (check only)",
    )
    ap.add_argument(
        "--require-populated",
        action="store_true",
        help="require populated bin hashes, HF source revisions/files, and decontamination sets (check only)",
    )
    args = ap.parse_args()
    if args.mode == "build":
        return build(version=args.version, committed_only=args.committed_only)
    return check(args.hash_bins, version=args.version, require_populated=args.require_populated)


if __name__ == "__main__":
    sys.exit(main())
