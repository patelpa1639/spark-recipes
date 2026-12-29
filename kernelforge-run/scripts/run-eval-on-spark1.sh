#!/usr/bin/env bash
# Run one small KernelForge baseline eval locally on Spark 1.
# Prerequisite: maintenance window open, TensorFold stopped, repo synced to /home/pranav/kernelforge.
set -euo pipefail

REPO="${REPO:-/home/pranav/kernelforge}"
WORKDIR="${WORKDIR:-/home/pranav/kernelforge-remote/v3}"
TASK="${1:-qwen_gated_delta}"
OUT="${OUT:-/home/pranav/kernelforge-remote/${TASK}-baseline.json}"

if [ ! -d "$REPO/kernelforge" ]; then
  echo "ERROR: $REPO does not look like a KernelForge checkout" >&2
  exit 1
fi

cd "$REPO"
mkdir -p "$WORKDIR"

export KERNELFORGE_EXEC_MODE=local
export KERNELFORGE_REMOTE_DIR="$WORKDIR"
export KERNELFORGE_NVCC=/usr/local/cuda/bin/nvcc
export KERNELFORGE_CUDA_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
export KERNELFORGE_IDLE_TIMEOUT="${KERNELFORGE_IDLE_TIMEOUT:-120}"

echo "task=$TASK exec_mode=$KERNELFORGE_EXEC_MODE workdir=$WORKDIR out=$OUT"
python3 -m kernelforge eval --task "$TASK" | tee "$OUT"
echo "saved $OUT"
