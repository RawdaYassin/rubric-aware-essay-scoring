#!/usr/bin/env bash
# Install the pinned T04 cloud GPU dependency stack (Kaggle/Colab Tesla T4).
# Refuses to run unless the caller explicitly acknowledges the cloud-only
# install guard. Model weights are not downloaded by this script.
set -euo pipefail

if [[ "${AES_ALLOW_CLOUD_GPU_INSTALL:-}" != "cloud-only" ]]; then
  echo "Refusing GPU dependency installation outside an approved cloud GPU runtime." >&2
  echo "Set AES_ALLOW_CLOUD_GPU_INSTALL=cloud-only for a disposable Kaggle/Colab runtime." >&2
  exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REQ_FILE="${REPO_ROOT}/requirements-gpu.txt"
if [[ ! -f "${REQ_FILE}" ]]; then
  echo "Missing GPU requirements file: ${REQ_FILE}" >&2
  exit 1
fi

echo "Installing pinned PyTorch cu126 wheel on the disposable cloud GPU runtime..."
"${PYTHON_BIN}" -m pip install --upgrade pip
"${PYTHON_BIN}" -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.9.1
echo "Installing pinned T04 GPU inference dependencies..."
"${PYTHON_BIN}" -m pip install -r "${REQ_FILE}"
echo "GPU dependency installation complete. Run scripts/cloud/verify_gpu_environment.py next."
