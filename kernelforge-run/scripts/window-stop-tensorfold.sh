#!/usr/bin/env bash
# Maintenance-window step: stop TensorFold without removing its container.
# Run on Spark 1 during the approved window. Does not touch the gateway or other services.
set -euo pipefail

NAME="${NAME:-qwen4-35b-a3b-fp8}"
OUT="${OUT:-/home/pranav/kernelforge-remote/qwen4-container-pre-kf.json}"
STOP_TIMEOUT="${STOP_TIMEOUT:-60}"

if ! docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "container $NAME not found; aborting" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT")"
docker inspect "$NAME" > "$OUT"
echo "saved inspect: $OUT"

running=$(docker inspect -f '{{.State.Running}}' "$NAME")
if [ "$running" = "true" ]; then
  echo "stopping $NAME (timeout ${STOP_TIMEOUT}s, container preserved)"
  docker stop -t "$STOP_TIMEOUT" "$NAME" >/dev/null
else
  echo "$NAME already stopped"
fi

running=$(docker inspect -f '{{.State.Running}}' "$NAME")
if [ "$running" != "false" ]; then
  echo "ERROR: $NAME still reports running=$running" >&2
  exit 1
fi
echo "$NAME stopped; container preserved for 'docker start $NAME'"

echo "== remaining GPU containers (stop these too for clean timing if approved) =="
docker ps --format '{{.Names}}\t{{.Image}}\t{{.Status}}' | grep -E 'qwen4|alfred|echo' || true

echo "== GPU compute apps =="
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>/dev/null || nvidia-smi
