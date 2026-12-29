# Findings

Inspection date: 2026-12-29. Sources: local repo `/Users/a180442/Documents/ChatGPT/Vmware/kernelforge` (commit `1d8aed4`) and read-only SSH inspection of Spark 1 (`100.107.155.60`, hostname `spark-7c5d`).

## 1. How the KernelForge GPU worker runs

Relevant code: `kernelforge/config.py`, `kernelforge/evaluator.py`, `kernelforge/cuda/worker.sh`.

### Controller requirements

- `pyproject.toml` declares `dependencies = []` and `requires-python = ">=3.10"`. The controller is stdlib-only.
- Run from a source checkout with `python3 -m kernelforge <cmd>`; no pip install required.
- `KERNELFORGE_EXEC_MODE`:
  - `ssh` (default): controller runs `ssh -o BatchMode=yes -o ConnectTimeout=10 -- <KERNELFORGE_SSH_HOST> <script>`. Default host alias is `spark2`.
  - `local`: controller runs `bash -c <script>` on the machine where the controller runs. Use this on Spark 1 itself.
- Any other value raises `KERNELFORGE_EXEC_MODE must be local or ssh`.

### Environment variables and defaults (`SparkConfig`)

| Variable | Default | Notes |
| --- | --- | --- |
| `KERNELFORGE_EXEC_MODE` | `ssh` | Set `local` on Spark 1 |
| `KERNELFORGE_SSH_HOST` | `spark2` | Only for `ssh` mode |
| `KERNELFORGE_SSH_JUMP` | empty | Optional `-J` jump host |
| `KERNELFORGE_REMOTE_DIR` | `kernelforge-remote/v3` | Holds `gpu.lock`; relative to controller cwd unless absolute |
| `KERNELFORGE_NVCC` | `/usr/local/cuda/bin/nvcc` | Must end in `bin/nvcc`; its parent-parent is mounted read-only |
| `KERNELFORGE_CUDA_ARCH` | `sm_121` | GB10 target |
| `KERNELFORGE_CUDA_IMAGE` | `nvcr.io/nvidia/pytorch:26.07-py3` | Must exist locally; worker uses `--pull=never` |
| `KERNELFORGE_IDLE_TIMEOUT` | `120` | Seconds to wait for GPU util <= 5% |
| `KERNELFORGE_ITERS` | `35` | Timing iterations |
| `KERNELFORGE_L2_FLUSH_MB` | `64` | L2 eviction buffer |
| `KERNELFORGE_ROOFLINE_GBPS` | `0` | Standalone eval reports bandwidth only unless set |
| `KERNELFORGE_GEN_URL` / `KERNELFORGE_GEN_MODEL` | empty / `Qwen4-35B-FP8` | Full chat-completions URL; default resolves SSH alias `spark1` port 8000 |
| `KERNELFORGE_CRITIC_URL` / `KERNELFORGE_CRITIC_MODEL` | empty / `Inkling-2-Mini` | Full chat-completions URL; default resolves SSH alias `spark2` port 8000 |
| `KERNELFORGE_GEN_TOKEN_FILE` | `~/.config/fieldsignal/spark-token` | Optional bearer token file |
| `KERNELFORGE_CRITIC_TOKEN_FILE` | `~/.config/fieldsignal/spark2-token` | Optional bearer token file |

### Exact worker invocation

For every evaluation the controller builds a shell script that:

1. `mkdir -p` the remote workdir and resolves `$(readlink -f <cuda_root>)`, then asserts `$toolkit/bin/nvcc` is executable.
2. Takes an exclusive `flock -w <idle_timeout+300>` on `<remote_workdir>/gpu.lock`.
3. Runs:

```sh
docker run --rm -i --pull=never --network none --gpus device=0 \
  --read-only --cap-drop ALL --security-opt no-new-privileges \
  --user "$(id -u):$(id -g)" \
  --tmpfs /tmp:rw,exec,nosuid,size=768m \
  --mount "type=bind,src=$toolkit,dst=/opt/kfcuda,readonly" \
  --workdir /tmp --env HOME=/tmp --pids-limit 128 --memory 6g --cpus 4 \
  --entrypoint /bin/bash <KERNELFORGE_CUDA_IMAGE> -c <worker.sh> kf \
  <arch> <seed> <iters> <flush_mb> <mode> <idle_timeout>
```

4. Feeds the rendered CUDA translation unit on stdin. No host home, repo, or credentials are mounted. Only the CUDA toolkit directory is mounted at `/opt/kfcuda`.
5. `--memory 6g` is host RAM, not GPU memory.

### Inside the container (`worker.sh`)

- Prepends `/opt/kfcuda/bin` to `PATH`.
- Compiles with `timeout -k 5 75 nvcc -std=c++17 -O3 -arch=sm_121 --ptxas-options=-v -lineinfo -Xcompiler -fopenmp input.cu -o bench`.
- Idle gate: loops up to `idle_timeout` seconds calling
  `nvidia-smi -i 0 --query-gpu=utilization.gpu --format=csv,noheader,nounits`.
  Proceeds only when the value is an integer `<= 5`; fails closed with `___KF_BUSY` on timeout or unavailable telemetry.
- Timing/probe runs: 6 s smoke check, then `timeout -k 3 40 ./bench ...`.
- Sanitizer runs: `timeout -k 5 150 compute-sanitizer --tool <mode> ...`.
- Controller-side subprocess timeout is `2 * idle_timeout + 630` seconds (870 s with defaults).
- `eval` and `tune` make no model calls. `sweep` and `evolve` do call the generator/critic.

## 2. Spark 1 inventory

### Host

- `aarch64`, Ubuntu 24.04 (`Linux spark-7c5d 7.0.0-1019-nvidia`).
- User `pranav` uid/gid `1000`, member of `docker` group.
- GPU: NVIDIA GB10, driver `580.178.04`, CUDA driver 13.0.
- Host CUDA toolkit: `/usr/local/cuda` -> `/usr/local/cuda-13.0`; `/usr/local/cuda/bin/nvcc` is CUDA `13.0.88`; `/usr/local/cuda/bin/compute-sanitizer` exists.
- Docker `29.6.2`, NVIDIA container runtime registered.
- Python `3.12.3` on host. Host has no `torch` (`ModuleNotFoundError`), which is fine because the controller needs only stdlib.
- Memory: 121 GiB total, 82 GiB used, 38 GiB available at inspection; swap 15 GiB, 5.7 GiB used.
- Disk: 946 GiB available on `/`.
- Existing `/home/pranav/kernelforge-remote/` contains only an old `roofline` binary and `roofline.cu` from Dec 28. Use a new absolute workdir `/home/pranav/kernelforge-remote/v3`.

### Docker images (relevant)

- `nvcr.io/nvidia/pytorch:26.07-py3`: 36.5 GB, `arm64/linux`, already present. Default KernelForge image works.
- `nvidia/cuda:13.0.2-devel-ubuntu24.04`: 10.5 GB, arm64, present.
- `nvidia/cuda:13.0.2-base-ubuntu24.04`: 560 MB, present.
- `python:3.12-slim`, `python:3.11-slim-bookworm`, `tensorfold:source` (2.44 GB), and many model images present.

### Ephemeral tool check with the exact KernelForge container flags

Using the same flags and toolkit mount as `_command()` with `--pull=never --network none --gpus device=0`:

- `/opt/kfcuda/bin/nvcc --version`: CUDA 13.0.88.
- `nvidia-smi -i 0 --query-gpu=utilization.gpu`: `0`.
- `nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks.mem,power.draw`: `48, 2405, [N/A], 12.54`.
- `/opt/kfcuda/bin/compute-sanitizer`: present.
- `torch` inside image: `2.13.0a0+9186a08b2c.nv26.07`, `torch.cuda.is_available() == True`.

Conclusion: KernelForge can run locally on Spark 1 with `KERNELFORGE_EXEC_MODE=local`, the default `nvcr.io/nvidia/pytorch:26.07-py3` image, and `/usr/local/cuda/bin/nvcc`. No image build or pull is needed.

### Running GPU containers

`nvidia-smi` on GB10 does not report memory totals, but lists compute processes:

| Container | Image | Restart policy | GPU process memory | Endpoint / notes |
| --- | --- | --- | ---: | --- |
| `qwen4-35b-a3b-fp8` | `tensorfold:source` | `unless-stopped` | ~51.5 GiB (PID 223106) | TensorFold Qwen4-35B-FP8 on `127.0.0.1:8888`; `/health` ok, active ~66 GB; started `2026-12-29T20:19:47Z` |
| `alfred-vl-4b-serve` | `tensorfold:source` | `no` | ~20.6 GiB (PID 31243) | Alfred-VL-4B on `127.0.0.1:8889`, up 2 days |
| `echo-alfred-qwen` | `sglang-omni-spark:22d4ace` | `unless-stopped` | ~3.0 GiB (PID 31349) | Up 2 days |
| `echo-heart-gpu` | `echo-heart-gpu:local` | `unless-stopped` | ~0.72 GiB (PID 31621) | Up 2 days |

Other non-GPU containers (pihole, family-*, fieldsignal, etc.) are unrelated and should not be touched.

### TensorFold and gateway services

- TensorFold container `qwen4-35b-a3b-fp8` runs:
  `tensorfold-native serve /huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/96ea0a8503cae69ab63ba4710bce595e50d2998e --name Qwen4-35B-FP8 --host 127.0.0.1 --port 8888 --context 524288 --kv-cache fp8 --parallel 16 --max-tokens 8192 --temperature 0.6 --top-p 0.95 --top-k 20 --backend cuda --prompt-cache-gib 16 --thinking --vision --vision-max-images 50`
  with the tuned `TF_*` environment and read-only HF cache bind `/home/pranav/.cache/huggingface:/huggingface`.
- Upstream scripts: `/home/pranav/ai/Qwen4-35B-FP8-DGX-Spark/start.sh` and `stop.sh`.
  - `stop.sh` stops **and removes** the container (`docker rm -f`). Avoid it for the window.
  - `start.sh` defaults to `HOST=0.0.0.0` and reads `.env` (`DFLASH=0`); it is not byte-identical to the current running config.
  - The exact matching launch recipe is `recipes/qwen4-35b-a3b-fp8-tensorfold-mtp-warm/launch.sh` in this repo, usable only as a recreation fallback if the container is removed.
- Gateway: systemd `spark-gateway.service` runs `/home/pranav/ai/gateway/gateway.py`, listening on `100.107.155.60:8000`, upstream `http://127.0.0.1:8888`, requires a local gateway token. Keep the gateway running; when TensorFold is stopped the gateway has no upstream and will error for callers.
- Token files `~/.config/fieldsignal/spark-token` and `spark2-token` do not exist on Spark 1. This matters only for model-driven commands run from Spark 1.

## 3. Blockers and risks

1. **GPU memory is not checked by KernelForge.** The worker only gates on utilization `<= 5%`. An idle TensorFold container holding ~66 GB can pass the gate, then a benchmark may contend, OOM, or produce invalid timings. TensorFold must be stopped for the window.
2. **Three other GPU containers remain.** `alfred-vl-4b-serve`, `echo-alfred-qwen`, and `echo-heart-gpu` still hold ~24 GiB and may generate intermittent GPU activity. That can trigger `stage: busy` failures or noisy timing. Stopping all four GPU containers is recommended; at minimum stop `qwen4-35b-a3b-fp8` and accept residual risk.
3. **Do not remove TensorFold.** Use `docker stop`/`docker start` so the exact command, env, and mounts are preserved. `stop.sh` removes the container and forces a recreate.
4. **Model-driven search cannot run while TensorFold is stopped.** `sweep` and `evolve` need the Qwen4 generator endpoint. Run only `eval`, `tune`, or `roofline` during the TensorFold-off window, or point `KERNELFORGE_GEN_URL` at another live endpoint (for example a Spark 2 generator, if approved).
5. **Default relative remote dir.** Set `KERNELFORGE_REMOTE_DIR=/home/pranav/kernelforge-remote/v3` so the lock location does not depend on cwd.
6. **Model endpoint defaults use SSH aliases.** On Spark 1, `_ssh_endpoint("spark1")` runs `ssh -G spark1`; no matching SSH alias was observed. Set explicit `KERNELFORGE_GEN_URL`/`KERNELFORGE_CRITIC_URL` for any later model-driven run.
7. **No `nvidia-smi` memory telemetry on GB10.** `memory.total`/`memory.used` return `[N/A]`; rely on container state and `nvidia-smi` process list to confirm GPU is clear.
8. **No PyTorch on host.** Not a blocker for KernelForge itself; PyTorch lives inside `nvcr.io/nvidia/pytorch:26.07-py3`.
