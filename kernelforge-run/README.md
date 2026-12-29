# KernelForge on Spark 1: inspection and maintenance-window plan

Status: plan only. No KernelForge eval, benchmark, container stop, or Spark 1 file change was performed. The only GPU-touching action during inspection was an ephemeral `docker run --rm` tool check (`nvcc --version`, `torch.cuda.is_available()`, `nvidia-smi` query) with no benchmark and no persistent change.

## Files

- [findings.md](findings.md): how the KernelForge GPU worker runs, what exists on Spark 1, and blockers.
- [runbook.md](runbook.md): exact step-by-step maintenance-window commands to sync, stop/restore TensorFold, and run one small eval.
- `scripts/preflight-readonly.sh`: read-only Spark 1 preflight.
- `scripts/window-stop-tensorfold.sh`: preserve config and stop only `qwen4-35b-a3b-fp8`.
- `scripts/window-restore-tensorfold.sh`: start the preserved container and wait for readiness.
- `scripts/run-eval-on-spark1.sh`: run `qwen_gated_delta` baseline eval in `local` mode.

## Short version

- KernelForge controller is stdlib-only Python >= 3.10. No install is needed to run `python3 -m kernelforge`.
- Use `KERNELFORGE_EXEC_MODE=local` on Spark 1. Default image `nvcr.io/nvidia/pytorch:26.07-py3` already exists there (arm64), nvcc 13.0.88 is at `/usr/local/cuda/bin/nvcc`, and Docker has the NVIDIA runtime.
- Spark 1 already runs four GPU containers: `qwen4-35b-a3b-fp8` (TensorFold, ~51.5 GiB device memory), `alfred-vl-4b-serve` (~20.6 GiB), `echo-alfred-qwen` (~3.0 GiB), and `echo-heart-gpu` (~0.72 GiB).
- KernelForge's idle gate checks only `utilization.gpu <= 5`; it does not check GPU memory. Running eval while TensorFold is up can pass the gate and then contend or fail. Stop TensorFold for the window; stopping the other three GPU containers is strongly recommended for clean timing.
- Do not use `stop.sh` for the window: it removes the container. Use `docker stop -t 60 qwen4-35b-a3b-fp8`, then restore with `docker start qwen4-35b-a3b-fp8`. The `unless-stopped` policy does not restart a manually stopped container.
- `eval` and `tune` need no model service. `sweep` and `evolve` need the Qwen4 generator, which is the TensorFold service being stopped, so defer them or point `KERNELFORGE_GEN_URL` elsewhere.
