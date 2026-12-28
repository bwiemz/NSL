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


def build_v3_committed_dict(bins: dict | None = None, decontamination: dict | None = None) -> dict:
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
            "drop_contaminated_default_for": ["stack", "distill"],
            "required_clean_splits": [
                "stack-train",
                "sft-train",
                "val-stack",
                "val-web",
                "val-sft",
            ],
            "benchmarks": {"humaneval": 1981, "mbpp": 5288},
            "status": "schema-committed; run tools/hfcorpus/decontaminate.py and manifest.py build --version 3 after full v3 extraction",
            "sets": {},
        }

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


def build(version: int = 3, committed_only: bool = False) -> int:
    out_path = manifest_path(version)
    mix_dir = MIX_V3 if version >= 3 else MIX_V2

    if version >= 3 and committed_only:
        man = build_v3_committed_dict()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n")
        print(f"wrote {out_path.relative_to(REPO)} (committed-only v3 schema + tokenizer pins)")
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

    decon_path = REPO / "data/text/decontamination.json"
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
        man = build_v3_committed_dict(bins=bins, decontamination=decontamination)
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
    print(
        f"wrote {out_path.relative_to(REPO)}: {len(bins)} bins, "
        f"{len(man['tokenizers_sha256'])} tokenizer hashes, {len(man['sources'])} sources"
    )
    return 0


def fail(msgs: list[str], msg: str) -> None:
    print(f"  FAIL  {msg}")
    msgs.append(msg)


def check(hash_bins: bool, version: int = 3) -> int:
    mpath = manifest_path(version)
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

    if hash_bins:
        mix_dir = MIX_V3 if version >= 3 else MIX_V2
        for b, entry in man.get("bins", {}).items():
            p = mix_dir / b
            if not p.exists():
                fail(bad, f"{b}: bin missing locally")
                continue
            got = sha256_file(p)
            if got != entry["sha256"]:
                fail(bad, f"{b}: sha256 {got[:12]}… != manifest {entry['sha256'][:12]}…")
            else:
                print(f"  PASS  {b} ({entry['tokens']:,} tokens)")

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
        help="also re-hash local bins (check only)",
    )
    args = ap.parse_args()
    if args.mode == "build":
        return build(version=args.version, committed_only=args.committed_only)
    return check(args.hash_bins, version=args.version)


if __name__ == "__main__":
    sys.exit(main())
