# Credits and Upstream Work

This repo would not exist without the following projects. I only claim the benchmark harness, experiment runner, the tuning sweep data, and the packaging in this repo.

## TensorFold

- Project: https://github.com/ashhart/TensorFold
- License: Apache-2.0
- Role: native CUDA inference engine used to serve Qwen4-35B-A3B-FP8 on DGX Spark (GB10)

## Qwen4-35B-A3B-FP8 DGX Spark recipe

- Project: https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark
- License: Apache-2.0 (see upstream repository)
- Role: base container recipe, FlashNext tuning, MTP serving setup, quality checks, and DGX Spark packaging

## Qwen4-35B-A3B NVFP4 + DFlash2 DGX Spark recipes

- Project: https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark
- Project: https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark
- Role: community NVFP4/DFlash2 recipes and patched TensorFold binaries. My NVFP4 runs are not active because the TensorFold NVFP4 build does not support vision. I only used them for comparison.

## Models and checkpoints

- Qwen4-35B-A3B-FP8: Qwen / Alibaba, Apache-2.0
- RadixArk Qwen4-35B-A3B-NVFP4 and DFlash2 drafter: RadixArk. The DFlash2 model card lists no license, so do not redistribute those weights; link to the Hugging Face card instead.

## KernelForge

- Project: local research work by the repo owner on GB10 kernel optimization. Not bundled here.

## Hardware

- NVIDIA DGX Spark (GB10)
