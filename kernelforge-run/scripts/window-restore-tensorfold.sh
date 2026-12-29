#!/usr/bin/env bash
# Maintenance-window step: start the preserved TensorFold container and wait for readiness.
# Run on Spark 1. Does not modify config, remove containers, or restart the gateway.
set -euo pipefail

NAME="${NAME:-qwen4-35b-a3b-fp8}"
URL="http://127.0.0.1:8888/v1/models"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-600}"

if ! docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "ERROR: container $NAME does not exist; recreate from the saved recipe" >&2
  exit 1
fi

if [ "$(docker inspect -f '{{.State.Running}}' "$NAME")" != "true" ]; then
  echo "starting $NAME"
  docker start "$NAME" >/dev/null
fi

echo "waiting for $URL (timeout ${WAIT_TIMEOUT}s)"
deadline=$((SECONDS + WAIT_TIMEOUT))
until curl -sf --max-time 3 "$URL" >/dev/null 2>&1; do
  if [ "$(docker inspect -f '{{.State.Running}}' "$NAME")" != "true" ]; then
    echo "ERROR: $NAME exited; last logs:" >&2
    docker logs --tail 60 "$NAME" >&2 || true
    exit 1
  fi
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "ERROR: timed out waiting for $URL; last logs:" >&2
    docker logs --tail 60 "$NAME" >&2 || true
    exit 1
  fi
  sleep 2
done

echo "ready"
curl -sS --max-time 5 http://127.0.0.1:8888/health | head -c 500
echo
docker inspect -f 'running={{.State.Running}} restarts={{.RestartCount}} image={{.Config.Image}}' "$NAME"
