# Spark Recipes

Tuned, reproducible inference recipes for NVIDIA DGX Spark (GB10, 128 GB unified memory).

This repo collects launch configs, benchmark tooling, and raw results from my two-Spark lab. Every recipe states what is upstream, what I changed, and what I measured.

## Recipes

| Recipe | Model | Engine | Vision | Single-stream code | Single-stream prose | Notes |
|---|---|---|---|---|---|---|
| [qwen4-35b-a3b-fp8-tensorfold-mtp-warm](recipes/qwen4-35b-a3b-fp8-tensorfold-mtp-warm/) | Qwen4-35B-A3B-FP8 | TensorFold + MTP | Yes | 90 to 96 tok/s | 89 to 93 tok/s | 512K context, 16 streams, best vision-safe config so far |
| [qwen4-35b-a3b-nvfp4-fast-tensorfold](recipes/qwen4-35b-a3b-nvfp4-fast-tensorfold/) | Qwen4-35B-A3B-NVFP4 | TensorFold + DFlash2 | No | 106.5 tok/s (125.1 greedy) | 91.5 tok/s | Text-only, 262K context, 6 streams; faster but no vision |

## What is here

- `bench/bench.py`: stdlib streaming benchmark for OpenAI-compatible endpoints. Records TTFT, client tok/s, engine tok/s, draft acceptance, and speculative stats.
- `bench/experiment.py`: restarts the Spark container from a saved `docker inspect` snapshot with environment overrides. Used for safe A/B sweeps and rollback.
- `recipes/`: per-recipe launch notes, env flags, results, and caveats.
- [PROFILE.md](PROFILE.md): `nsys` decode profile for the vision FP8 recipe.
- [KERNELFORGE.md](KERNELFORGE.md): KernelForge plan and status. Kernel patch not yet verified.

## What I measured on Spark 1

Original Qwen4-35B-FP8 MTP baseline, then the tuned config:

| Setup | Code T=0.7 | Prose T=0.7 | Code T=0.0 | 4-stream aggregate |
|---|---:|---:|---:|---:|
| Original FP8 MTP baseline | 65 to 73 | 51 to 66 | 86 to 98 | 133 |
| Tuned FP8 MTP | 93 to 96 | 89 to 93 | 99 to 101 | 200 |

The tuned config is about 45 to 50% faster single-stream and about 50% faster at 4 streams than the baseline.

## Hardware and stack

- NVIDIA DGX Spark, GB10, 121 GiB unified memory, CUDA 13, driver 580.178.04
- TensorFold native CUDA engine
- Qwen4-35B-A3B-FP8 checkpoint
- Vision enabled, 512K context

## Attribution

This work builds on open-source and community work. See [CREDITS.md](CREDITS.md). Nothing here is affiliated with or endorsed by the upstream projects.

## License

My original code and docs in this repo are MIT licensed. Upstream projects, models, and checkpoints keep their own licenses.
