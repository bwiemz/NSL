#!/usr/bin/env python3
"""
Standalone Pure-CUDA Build & Static PTXAS/SASS Auditor for NSL's OS4-RHT4-PrecondQMC
`sm_120a` Blackwell Kernel Library (`libnsl_os4_sm120.so`).

Compiles vendored `fused_final.cu` + 22 `fused_final*.cuh` headers (zero PyTorch/Python
headers) using `/opt/cuda/bin/nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a`
into NVMe (`target/os4_sm120/`, never `/tmp`), verifies pinned `SHA256SUMS`, enforces
strict 0 register spills (`LDL=0, STL=0`, 0 stack frame), SMEM <= 99 KB, 0 banned SM100
instructions (`UTMMA`/`TCG`/`TCGEN05`), and checks exported `extern "C"` C-ABI symbols.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

KERNEL_SRC_DIR = Path(__file__).resolve().parent
NSL_ROOT = KERNEL_SRC_DIR.parents[3]
DEFAULT_OUT_DIR = NSL_ROOT / "target" / "os4_sm120"

CUDA_HOME = Path(os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME") or "/opt/cuda")
NVCC = str(CUDA_HOME / "bin" / "nvcc")
CUOBJDUMP = str(CUDA_HOME / "bin" / "cuobjdump")
CUDA_LIB64 = str(CUDA_HOME / "lib64")
CUDA_INC = str(CUDA_HOME / "include")
CCCL_INC = str(CUDA_HOME / "include" / "cccl")


def verify_sha256sums(src_dir: Path = KERNEL_SRC_DIR) -> int:
    manifest = src_dir / "SHA256SUMS"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing vendored checksum manifest: {manifest}")
    checked = 0
    for raw_line in manifest.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"Malformed SHA256SUMS line: {raw_line!r}")
        expected_hex, rel_name = parts
        target = src_dir / rel_name
        if not target.is_file():
            raise FileNotFoundError(f"Missing vendored file listed in SHA256SUMS: {target}")
        actual_hex = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual_hex != expected_hex:
            raise RuntimeError(
                f"SHA256 mismatch for {rel_name}: expected {expected_hex}, got {actual_hex}"
            )
        checked += 1
    if checked < 23:
        raise RuntimeError(f"Expected at least 23 vendored files in SHA256SUMS, found {checked}")
    return checked


def parse_ptxas_log(ptxas_text: str) -> List[Dict[str, object]]:
    entries: List[Dict[str, object]] = []
    pattern = re.compile(
        r"Compiling entry function '([^']+)'.*?\n"
        r"(?:.*?\n)*?"
        r".*?(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\n"
        r".*?Used (\d+) registers(?:.*?(\d+) bytes smem)?",
        re.MULTILINE,
    )
    for m in pattern.finditer(ptxas_text):
        entries.append(
            {
                "name": m.group(1),
                "stack": int(m.group(2)),
                "spill_stores": int(m.group(3)),
                "spill_loads": int(m.group(4)),
                "regs": int(m.group(5)),
                "smem": int(m.group(6)) if m.group(6) is not None else 0,
            }
        )
    return entries


def audit_sass(so_path: Path) -> Dict[str, int]:
    sass = subprocess.check_output([CUOBJDUMP, "--dump-sass", str(so_path)], text=True)
    pats = (
        "HMMA",
        "QMMA",
        "OMMA",
        "LDSM",
        "LDGSTS",
        "LDG.E.128",
        "STG.E.128",
        "F2FP",
        "LDL",
        "STL",
        "UTMMA",
        "TCG",
        "TCGEN05",
    )
    counts = {p: len(re.findall(r"\b" + re.escape(p), sass)) for p in pats}
    if counts["UTMMA"] > 0 or counts["TCG"] > 0 or counts["TCGEN05"] > 0:
        raise RuntimeError(f"BANNED SM100 instruction detected in {so_path.name}: {counts}")
    if counts["LDL"] > 0 or counts["STL"] > 0:
        raise RuntimeError(f"Local spill instruction (LDL/STL) detected in {so_path.name}: {counts}")
    return counts


def audit_exported_symbols(so_path: Path) -> Tuple[List[str], List[str]]:
    nm_out = subprocess.check_output(["nm", "-D", "--defined-only", str(so_path)], text=True)
    launch_syms: List[str] = []
    query_syms: List[str] = []
    for line in nm_out.splitlines():
        parts = line.split()
        if len(parts) < 3 or parts[1] != "T":
            continue
        sym = parts[2]
        if sym.startswith("launch_") and sym.endswith("_final"):
            launch_syms.append(sym)
        elif sym.startswith("query_") and sym.endswith("_final"):
            query_syms.append(sym)
    launch_syms.sort()
    query_syms.sort()
    if not launch_syms:
        raise RuntimeError(f"No extern \"C\" launch_*_final symbols exported from {so_path}")
    return launch_syms, query_syms


def build_os4_sm120(
    out_dir: Path = DEFAULT_OUT_DIR,
    force: bool = False,
    strict_no_spills: bool = True,
    extra_nvcc_flags: Optional[List[str]] = None,
) -> Path:
    resolved_out = out_dir.resolve()
    if str(resolved_out).startswith("/tmp"):
        raise ValueError(f"Refusing to stage CUDA build artifacts in /tmp: {resolved_out}")

    checked = verify_sha256sums(KERNEL_SRC_DIR)
    print(f"[build_os4_sm120] SHA256SUMS verified ({checked}/23 vendored files intact)", flush=True)

    cu_src = KERNEL_SRC_DIR / "fused_final.cu"
    headers = sorted(KERNEL_SRC_DIR.glob("fused_final*.cuh"))
    newest_src = max([cu_src.stat().st_mtime] + [h.stat().st_mtime for h in headers])

    resolved_out.mkdir(parents=True, exist_ok=True)
    so_out = resolved_out / "libnsl_os4_sm120.so"
    ptxas_log = resolved_out / "ptxas_os4_sm120.log"

    if not force and so_out.is_file() and ptxas_log.is_file() and so_out.stat().st_mtime >= newest_src:
        print(f"[build_os4_sm120] Up-to-date: {so_out}", flush=True)
        return so_out

    build_tmp = resolved_out / "build_tmp"
    shutil.rmtree(build_tmp, ignore_errors=True)
    build_tmp.mkdir(parents=True, exist_ok=True)
    cu_obj = build_tmp / "fused_final_cu.o"

    # Keep nvcc/ptxas temporary files on NVMe, never in RAM-backed /tmp.
    env = os.environ.copy()
    env["TMPDIR"] = str(build_tmp)
    env["TEMP"] = str(build_tmp)
    env["TMP"] = str(build_tmp)

    try:
        nvcc_cmd: List[str] = [
            NVCC,
            "-O3",
            "-std=c++17",
            "-gencode=arch=compute_120a,code=sm_120a",
            "--expt-relaxed-constexpr",
            "--ptxas-options=-v",
            "-lineinfo",
            "-Xcompiler",
            "-fPIC",
            f"-I{KERNEL_SRC_DIR}",
            f"-I{CUDA_INC}",
            f"-I{CCCL_INC}",
        ]
        if extra_nvcc_flags:
            nvcc_cmd.extend(extra_nvcc_flags)
        nvcc_cmd.extend(["-c", str(cu_src), "-o", str(cu_obj)])

        print(
            "[build_os4_sm120] Compiling fused_final.cu with nvcc "
            "(-gencode=arch=compute_120a,code=sm_120a, pure CUDA, 0 PyTorch)...",
            flush=True,
        )
        res_cu = subprocess.run(nvcc_cmd, capture_output=True, text=True, env=env)
        ptxas_text = (res_cu.stdout or "") + "\n" + (res_cu.stderr or "")
        ptxas_log.write_text(ptxas_text, encoding="utf-8")
        if res_cu.returncode != 0:
            print(ptxas_text, file=sys.stderr, flush=True)
            raise RuntimeError(f"nvcc compilation failed for {cu_src} (rc={res_cu.returncode})")

        entries = parse_ptxas_log(ptxas_text)
        max_regs = max((int(e["regs"]) for e in entries), default=0)
        max_smem = max((int(e["smem"]) for e in entries), default=0)
        spilled = [
            e
            for e in entries
            if int(e["stack"]) > 0 or int(e["spill_stores"]) > 0 or int(e["spill_loads"]) > 0
        ]
        print(
            f"[build_os4_sm120] ptxas_os4_sm120.log: kernels={len(entries)}, "
            f"max_regs={max_regs}, max_static_smem={max_smem}B, spilled={len(spilled)}",
            flush=True,
        )
        if not entries:
            raise RuntimeError("ptxas log parsed 0 kernels; check nvcc --ptxas-options=-v output")
        if max_smem > 99 * 1024:
            raise RuntimeError(f"SMEM exceeds 99 KB sm_120a limit: {max_smem}B")
        if strict_no_spills and spilled:
            raise RuntimeError(f"Register spills / stack frames detected: {spilled}")

        link_cmd: List[str] = [
            "g++",
            "-shared",
            str(cu_obj),
            f"-L{CUDA_LIB64}",
            f"-Wl,-rpath,{CUDA_LIB64}",
            "-lcudart",
            "-ldl",
            "-o",
            str(so_out),
        ]
        print(f"[build_os4_sm120] Linking standalone {so_out.name}...", flush=True)
        res_link = subprocess.run(link_cmd, capture_output=True, text=True, env=env)
        if res_link.returncode != 0:
            print(res_link.stdout, file=sys.stderr)
            print(res_link.stderr, file=sys.stderr)
            raise RuntimeError(f"Linking failed for {so_out} (rc={res_link.returncode})")

        counts = audit_sass(so_out)
        print(
            f"[build_os4_sm120] SASS audit PASS: "
            f"HMMA={counts['HMMA']} | QMMA={counts['QMMA']} | OMMA={counts['OMMA']} | "
            f"LDSM={counts['LDSM']} | LDGSTS={counts['LDGSTS']} | "
            f"LDG.E.128={counts['LDG.E.128']} | STG.E.128={counts['STG.E.128']} | "
            f"F2FP={counts['F2FP']} | LDL={counts['LDL']} | STL={counts['STL']} | "
            f"UTMMA={counts['UTMMA']} | TCG={counts['TCG']} | TCGEN05={counts['TCGEN05']}",
            flush=True,
        )

        launch_syms, query_syms = audit_exported_symbols(so_out)
        print(
            f"[build_os4_sm120] Exported C ABI PASS: "
            f"{len(launch_syms)} launch_*_final + {len(query_syms)} query_*_final symbols",
            flush=True,
        )
        return so_out
    finally:
        shutil.rmtree(build_tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build standalone NSL OS4-RHT4-PrecondQMC sm_120a CUDA shared library."
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"NVMe output directory (default: {DEFAULT_OUT_DIR})",
    )
    ap.add_argument("--force", action="store_true", help="Force clean rebuild from scratch")
    ap.add_argument(
        "--allow-spills",
        action="store_true",
        help="Allow register spills (not recommended; default enforces strict 0 spills)",
    )
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify SHA256SUMS and audit an already-built libnsl_os4_sm120.so without compiling",
    )
    args = ap.parse_args()

    if args.verify_only:
        checked = verify_sha256sums(KERNEL_SRC_DIR)
        so_path = args.out_dir.resolve() / "libnsl_os4_sm120.so"
        counts = audit_sass(so_path)
        launch_syms, query_syms = audit_exported_symbols(so_path)
        print(
            f"[build_os4_sm120] Verify-only PASS: sha256={checked}/23, "
            f"HMMA={counts['HMMA']}, QMMA={counts['QMMA']}, OMMA={counts['OMMA']}, "
            f"LDL={counts['LDL']}, STL={counts['STL']}, UTMMA={counts['UTMMA']}, "
            f"TCG={counts['TCG']}, launch={len(launch_syms)}, query={len(query_syms)}",
            flush=True,
        )
        return

    so = build_os4_sm120(
        out_dir=args.out_dir,
        force=args.force,
        strict_no_spills=not args.allow_spills,
    )
    print(f"[build_os4_sm120] Ready: {so}", flush=True)


if __name__ == "__main__":
    main()
