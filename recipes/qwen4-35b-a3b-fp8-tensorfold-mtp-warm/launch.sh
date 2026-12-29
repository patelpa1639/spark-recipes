#!/usr/bin/env bash
# Launch Qwen4-35B-A3B-FP8 on one DGX Spark with the tuned vision-capable MTP config.
# Prerequisite: the upstream Mia's AI Lab recipe has built the tensorfold:source image
# and the model is in the Hugging Face cache. See README.md.
set -euo pipefail

HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
IMAGE="${IMAGE:-tensorfold:source}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-fp8}"
PORT="${PORT:-8888}"
MODEL_SNAPSHOT="${MODEL_SNAPSHOT:-$HF_CACHE/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/96ea0a8503cae69ab63ba4710bce595e50d2998e}"
MODEL_IN_CONTAINER="/huggingface/${MODEL_SNAPSHOT#"$HF_CACHE"/}"

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

exec docker run -d \
  --name "$CONTAINER_NAME" \
  --gpus all \
  --ipc=host \
  --network host \
  --restart unless-stopped \
  --entrypoint tensorfold-native \
  -v "$HF_CACHE:/huggingface:ro" \
  -e HF_HOME=/huggingface \
  -e TENSORFOLD_MEMORY_RESERVE_GIB=4 \
  -e TF_FLASHNEXT_KV_PAGES=256 \
  -e TF_FLASHNEXT_KV_PAGES_ALL=0 \
  -e TF_FLASHNEXT_CONFIDENCE=-0.5 \
  -e TF_FLASHNEXT_DRAFTS=15 \
  -e TF_FLASHNEXT_DRAFTS_GREEDY=15 \
  -e TF_FLASHNEXT_GRAPH_TAIL=1 \
  -e TF_FLASHNEXT_DECODE_GRAPH=1 \
  -e TF_FLASHNEXT_WINDOW_GRAPH_PARITY=1 \
  -e TF_FLASHNEXT_GATHER_EARLY=1 \
  -e TF_FLASHNEXT_PREFILL_MTP_LEAN=1 \
  -e TF_FLASHNEXT_GDN_CHAIN_TPR=0 \
  -e TF_FLASHNEXT_WARM_AHEAD=1 \
  -e TF_FLASHNEXT_FUSED_SPLIT=1 \
  -e TF_FLASHNEXT_ATTN_LANES=1 \
  -e TF_FLASHNEXT_DENSE_FP8=1 \
  -e TF_FLASHNEXT_HC_FP8=1 \
  -e TF_FLASHNEXT_HEAD_FP8=1 \
  -e TF_FLASHNEXT_POOLED_FP8=1 \
  -e TF_FLASHNEXT_MOE_DECODE_FP8=1 \
  -e TF_QMMF_HALF_BN=1 \
  -e TF_FLASHNEXT_CHUNK=4352 \
  -e TENSORFOLD_PREFILL_SHARE=0.68 \
  -e TF_FLASHNEXT_TABLE_WARM=1 \
  -e TF_FLASHNEXT_CHUNK_SOLO=16384 \
  -e TF_MTP_TREES=1 \
  "$IMAGE" serve "$MODEL_IN_CONTAINER" \
    --name Qwen4-35B-FP8 \
    --host 127.0.0.1 \
    --port "$PORT" \
    --context 524288 \
    --kv-cache fp8 \
    --parallel 16 \
    --max-tokens 8192 \
    --temperature 0.6 \
    --top-p 0.95 \
    --top-k 20 \
    --backend cuda \
    --prompt-cache-gib 16 \
    --thinking \
    --vision \
    --vision-max-images 50
