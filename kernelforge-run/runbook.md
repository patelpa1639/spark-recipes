# Maintenance-window runbook: KernelForge eval on Spark 1

Goal: run a small baseline eval (`qwen_gated_delta`) locally on Spark 1 during a planned maintenance window, then restore TensorFold exactly as it was.

Assumptions:
- Operator runs commands from the MacBook unless marked "on Spark 1".
- Spark 1 SSH: `ssh -o BatchMode=yes -i ~/.ssh/codex_spark_ed25519 pranav@100.107.155.60`
- Spark 1 is `100.107.155.60`, hostname `spark-7c5d`.
- No step below has been executed as part of this plan.

## Step 0: Pre-window checks (no GPU disturbance)

On Spark 1, run the read-only preflight:

```sh
ssh -o BatchMode=yes -i ~/.ssh/codex_spark_ed25519 pranav@100.107.155.60 \
  'bash -s' < /Users/a180442/Documents/spark-recipes/kernelforge-run/scripts/preflight-readonly.sh
```

Confirm:
- `docker`, `nvcc` 13.0.88, `compute-sanitizer`, and `nvcr.io/nvidia/pytorch:26.07-py3` are present.
- `qwen4-35b-a3b-fp8` is running and healthy.
- Free disk > 2 GB; free RAM after stopping GPU containers will be ample.

Copy KernelForge source to Spark 1 now (safe; does not touch GPU or TensorFold):

```sh
rsync -az \
  --exclude '.git' --exclude 'runs' --exclude 'dist' --exclude '.ruff_cache' \
  --exclude 'kernelforge_gb10.egg-info' --exclude '__pycache__' \
  -e "ssh -o BatchMode=yes -i $HOME/.ssh/codex_spark_ed25519" \
  /Users/a180442/Documents/ChatGPT/Vmware/kernelforge/ \
  pranav@100.107.155.60:/home/pranav/kernelforge/
```

Verify controller imports on Spark 1 without running any GPU work:

```sh
ssh -o BatchMode=yes -i ~/.ssh/codex_spark_ed25519 pranav@100.107.155.60 \
  'cd /home/pranav/kernelforge && python3 -m kernelforge --help | head -20'
```

Optional: save the current TensorFold container definition for rollback:

```sh
mkdir -p /Users/a180442/Documents/spark-recipes/kernelforge-run/backups
ssh -o BatchMode=yes -i ~/.ssh/codex_spark_ed25519 pranav@100.107.155.60 \
  'docker inspect qwen4-35b-a3b-fp8' \
  > /Users/a180442/Documents/spark-recipes/kernelforge-run/backups/qwen4-container-pre-kf.json
```

## Step 1: Open maintenance window and stop TensorFold safely

Announce the window. Existing callers of port 8888/8000 will fail while TensorFold is down. Keep `spark-gateway.service` running.

On Spark 1, stop only TensorFold and preserve the container:

```sh
ssh -o BatchMode=yes -i ~/.ssh/codex_spark_ed25519 pranav@100.107.155.60 \
  'bash -s' < /Users/a180442/Documents/spark-recipes/kernelforge-run/scripts/window-stop-tensorfold.sh
```

This script:
- saves `docker inspect qwen4-35b-a3b-fp8` to `/home/pranav/kernelforge-remote/qwen4-container-pre-kf.json`,
- runs `docker stop -t 60 qwen4-35b-a3b-fp8` (does **not** remove it),
- verifies `.State.Running == false`,
- prints remaining GPU containers.

Verify GPU compute processes are gone except unrelated containers:

```sh
ssh -o BatchMode=yes -i ~/.ssh/codex_spark_ed25519 pranav@100.107.155.60 \
  'nvidia-smi; docker ps --format "{{.Names}}\t{{.Status}}" | grep -E "qwen4|alfred|echo"'
```

### Recommended: stop the other GPU containers for clean timing

These three still hold ~24 GiB and can cause `stage: busy` or noisy timings. Stopping them takes Alfred-VL (port 8889) and the two echo services offline for the window. If that is not approved, skip this block and accept residual risk.

```sh
ssh -o BatchMode=yes -i ~/.ssh/codex_spark_ed25519 pranav@100.107.155.60 \
  'docker stop -t 30 echo-heart-gpu echo-alfred-qwen alfred-vl-4b-serve'
```

Confirm only non-GPU containers remain and GPU processes are empty:

```sh
ssh -o BatchMode=yes -i ~/.ssh/codex_spark_ed25519 pranav@100.107.155.60 \
  'nvidia-smi; free -h'
```

## Step 2: Run the small eval on Spark 1

Copy the helper scripts to Spark 1 once:

```sh
rsync -az -e "ssh -o BatchMode=yes -i $HOME/.ssh/codex_spark_ed25519" \
  /Users/a180442/Documents/spark-recipes/kernelforge-run/scripts/ \
  pranav@100.107.155.60:/home/pranav/kernelforge-window-scripts/
```

Run the eval wrapper on Spark 1. It uses `local` mode, the pre-existing image, absolute workdir, and tees the JSON result to disk:

```sh
ssh -o BatchMode=yes -i ~/.ssh/codex_spark_ed25519 pranav@100.107.155.60 \
  'bash /home/pranav/kernelforge-window-scripts/run-eval-on-spark1.sh'
```

Equivalent explicit command on Spark 1:

```sh
cd /home/pranav/kernelforge
export KERNELFORGE_EXEC_MODE=local
export KERNELFORGE_REMOTE_DIR=/home/pranav/kernelforge-remote/v3
export KERNELFORGE_NVCC=/usr/local/cuda/bin/nvcc
export KERNELFORGE_CUDA_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
export KERNELFORGE_IDLE_TIMEOUT=120
python3 -m kernelforge eval --task qwen_gated_delta \
  | tee /home/pranav/kernelforge-remote/qwen_gated_delta-baseline.json
```

What to expect:
- Compile limit 75 s, smoke 6 s, timed run 40 s, controller timeout 870 s with default idle timeout.
- Success: exit code 0, JSON with `"ok": true`, `"stage": "ok"`, nonzero `median_us` and `achieved_gbps`.
- `stage: "busy"` means something still used the GPU above 5%; check `nvidia-smi` and stop remaining GPU containers.
- No model service is called by `eval`.

Optional sanity check before or after the eval (runs a streaming copy probe):

```sh
cd /home/pranav/kernelforge
KERNELFORGE_EXEC_MODE=local KERNELFORGE_REMOTE_DIR=/home/pranav/kernelforge-remote/v3 \
  python3 -m kernelforge roofline
```

Copy the result back to the Mac:

```sh
rsync -az -e "ssh -o BatchMode=yes -i $HOME/.ssh/codex_spark_ed25519" \
  pranav@100.107.155.60:/home/pranav/kernelforge-remote/qwen_gated_delta-baseline.json \
  /Users/a180442/Documents/spark-recipes/kernelforge-run/
```

## Step 3: Restore TensorFold

Restore in reverse order if other GPU containers were stopped:

```sh
ssh -o BatchMode=yes -i ~/.ssh/codex_spark_ed25519 pranav@100.107.155.60 \
  'docker start alfred-vl-4b-serve echo-alfred-qwen echo-heart-gpu'
```

Then start the preserved TensorFold container and wait for readiness:

```sh
ssh -o BatchMode=yes -i ~/.ssh/codex_spark_ed25519 pranav@100.107.155.60 \
  'bash -s' < /Users/a180442/Documents/spark-recipes/kernelforge-run/scripts/window-restore-tensorfold.sh
```

Manual equivalent:

```sh
ssh -o BatchMode=yes -i ~/.ssh/codex_spark_ed25519 pranav@100.107.155.60 \
  'docker start qwen4-35b-a3b-fp8'
```

Wait for `http://127.0.0.1:8888/v1/models` and check health:

```sh
ssh -o BatchMode=yes -i ~/.ssh/codex_spark_ed25519 pranav@100.107.155.60 \
  'for i in $(seq 1 300); do curl -sf --max-time 3 http://127.0.0.1:8888/v1/models >/dev/null && break; sleep 2; done; curl -sS --max-time 5 http://127.0.0.1:8888/health; echo; docker inspect -f "running={{.State.Running}} restarts={{.RestartCount}}" qwen4-35b-a3b-fp8'
```

Verify:
- `/health` returns `"status": "ok"` and model `Qwen4-35B-FP8`.
- `docker ps` shows `qwen4-35b-a3b-fp8` up with the original `tensorfold:source` image.
- `spark-gateway.service` is still active: `systemctl is-active spark-gateway.service`.
- If callers use the gateway, send one token-authenticated request using the existing client, without printing the token.
- Compare restored config to backup if desired:
  `docker inspect qwen4-35b-a3b-fp8` vs `/home/pranav/kernelforge-remote/qwen4-container-pre-kf.json`.

## Step 4: Close the window

- Confirm no leftover KernelForge containers: `docker ps -a --format '{{.Names}}' | grep -i kernelforge || true` (worker uses `--rm`).
- Keep or remove `/home/pranav/kernelforge` and `/home/pranav/kernelforge-remote/v3` as desired. The lock file is harmless.
- Record result path and timings in the handoff note.

## Rollback if `docker start` fails

1. Inspect logs:
   `docker logs --tail 100 qwen4-35b-a3b-fp8`
2. If container exists but is unhealthy, do not delete it until the inspect backup is copied off-box.
3. If the container was removed, recreate from the exact matching recipe
   `recipes/qwen4-35b-a3b-fp8-tensorfold-mtp-warm/launch.sh` in `/Users/a180442/Documents/spark-recipes` (copy to Spark 1 and run). Avoid `/home/pranav/ai/Qwen4-35B-FP8-DGX-Spark/stop.sh` because it removes the container; `start.sh` differs in bind address (`0.0.0.0`) and `.env` flags.

## Later: model-driven search

During this window, only `eval`, `tune`, and `roofline` are viable because TensorFold (the Qwen4 generator) is stopped. For `sweep` or `evolve` later, either:
- restore TensorFold and accept that GPU eval will contend with the live model, or
- schedule a separate window where generation runs on Spark 2 / another endpoint and Spark 1 GPU is free for eval.

If running model-driven commands from Spark 1, set explicit endpoints (the SSH alias default will not resolve):

```sh
export KERNELFORGE_GEN_URL=http://<generator-host>:8000/v1/chat/completions
export KERNELFORGE_GEN_MODEL=Qwen4-35B-FP8
export KERNELFORGE_GEN_TOKEN_FILE=/path/to/generator-token
export KERNELFORGE_CRITIC_URL=http://<critic-host>:8000/v1/chat/completions
export KERNELFORGE_CRITIC_MODEL=Inkling-2-Mini
export KERNELFORGE_CRITIC_TOKEN_FILE=/path/to/critic-token
```
