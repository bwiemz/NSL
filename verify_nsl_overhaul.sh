#!/usr/bin/env bash
# Master verification script for the NSL overhaul (Gates 1-5).
# Owns verification of diet/build, workspace tests, 10 blind tasks,
# filtered compute-sanitizer + 500-step soak, and PyTorch 125M BF16 parity.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/home/brandon/Projects/ai_design_testing/.venv-train/bin/python}"
export TMPDIR="${REPO_ROOT}/.cache/tmp"
export TORCHINDUCTOR_CACHE_DIR="${REPO_ROOT}/.cache/torchinductor"
export TRITON_CACHE_DIR="${REPO_ROOT}/.cache/triton"
mkdir -p "${TMPDIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"
export CARGO_BUILD_JOBS=2
export RUST_TEST_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=2
export MAX_JOBS=2
export CUDARC_CUDA_VERSION="${CUDARC_CUDA_VERSION:-13040}"
export NSL_STDLIB_PATH="${REPO_ROOT}/stdlib"

HEAVY_LOCK="${REPO_ROOT}/.heavy_job.lock"
NSL_BIN="${NSL_BIN:-${REPO_ROOT}/target/release/nsl}"
PARITY_NSL="${PARITY_NSL:-${REPO_ROOT}/benchmarks/llama125m_nsl_parity.nsl}"
PARITY_BF16_NSL="${PARITY_BF16_NSL:-${REPO_ROOT}/benchmarks/llama125m_nsl_parity_bf16.nsl}"
SOAK_NSL="${SOAK_NSL:-${REPO_ROOT}/benchmarks/llama125m_nsl_soak500.nsl}"

echo "=== NSL Overhaul Verification Suite ==="
free -h
df -h /tmp
nvidia-smi --query-gpu=name,memory.total,memory.free,memory.used --format=csv,noheader

echo "--- Gate 1: Compiler & Artifact Diet ---"
flock "${HEAVY_LOCK}" "${PYTHON_BIN}" "${REPO_ROOT}/verification/gate1_diet.py" --no-heavy-lock

echo "--- Gate 2: Workspace Test Suite ---"
NSL_HEAVY_LOCK_HELD=1 flock "${HEAVY_LOCK}" bash "${REPO_ROOT}/verification/gate2_tests.sh"

if [[ ! -x "${NSL_BIN}" ]]; then
  echo "[verify] Building release+cuda nsl binary (-j2)..."
  flock "${HEAVY_LOCK}" cargo build --release --features cuda -j2
fi

echo "--- Gate 3: 10 Blind NSL Tasks ---"
flock "${HEAVY_LOCK}" "${PYTHON_BIN}" "${REPO_ROOT}/verification/gate3_eval.py" --nsl "${NSL_BIN}"

echo "--- Gate 4: Filtered compute-sanitizer + 500-step Soak ---"
if [[ -f "${SOAK_NSL}" ]]; then
  flock "${HEAVY_LOCK}" flock /tmp/forge3d_gpu0.lock "${PYTHON_BIN}" "${REPO_ROOT}/verification/gate4_sanitizer_soak.py" \
    --nsl "${NSL_BIN}" --soak-nsl "${SOAK_NSL}" --no-flock --no-heavy-lock
else
  echo "[verify] Note: ${SOAK_NSL} not found; running sanitizer unit suite only (--skip-soak)"
  flock "${HEAVY_LOCK}" flock /tmp/forge3d_gpu0.lock "${PYTHON_BIN}" "${REPO_ROOT}/verification/gate4_sanitizer_soak.py" \
    --nsl "${NSL_BIN}" --skip-soak --no-flock --no-heavy-lock
fi

echo "--- Gate 5: PyTorch 125M BF16 Parity, VRAM & Speed ---"
if [[ -f "${PARITY_NSL}" ]]; then
  EXTRA_BF16_ARG=()
  if [[ -f "${PARITY_BF16_NSL}" ]]; then
    EXTRA_BF16_ARG=(--bf16-program "${PARITY_BF16_NSL}")
  fi
  flock "${HEAVY_LOCK}" flock /tmp/forge3d_gpu0.lock "${PYTHON_BIN}" "${REPO_ROOT}/verification/gate5_pytorch_parity.py" \
    --nsl "${NSL_BIN}" --program "${PARITY_NSL}" "${EXTRA_BF16_ARG[@]}" --ref-arm both --no-flock --no-heavy-lock
else
  echo "[verify] FAIL: missing ${PARITY_NSL} for Gate 5 parity benchmark"
  exit 1
fi

echo "=== ALL GATES PASSED ==="
