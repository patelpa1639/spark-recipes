# Qwen4-35B-A3B NVFP4 fast on DGX Spark, TensorFold + DFlash2

Text-only single-Spark recipe built on the community NVFP4 + DFlash2 work by tonyd2wild and drowzeys.

## Result

Measured on one NVIDIA DGX Spark (GB10, 121 GiB unified memory, driver 580.178.04, CUDA 13.0), `max_tokens=384`, thinking off, 3 runs per cell:

| Metric | NVFP4 fast, text-only |
|---|---:|---:|
| Code, T=0.7 | **106.5 tok/s** |
| Prose, T=0.7 | **91.5 tok/s** |
| Code, T=0.0 | **125.1 tok/s** |
| 4-stream aggregate | **217 tok/s** |
| Draft acceptance | 40 to 63% |

This is about 11% faster than my tuned FP8 recipe on sampled code, about 25% faster on greedy code, and about 8% faster at 4 streams.

## Important limitation

**No vision.** The TensorFold NVFP4 build used here reports no image support. If you need image input, use the FP8 recipe instead.

Other differences from the FP8 recipe:
- 262K context instead of 512K
- 6 parallel streams instead of 16
- No prompt cache
- Rejects non-zero presence/frequency penalties
- Text only

## Upstream pieces

- TensorFold engine: https://github.com/ashhart/TensorFold
- NVFP4 checkpoint: https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4
- DFlash2 drafter: https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
- Recipe and launcher: https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark
- Patched TensorFold binary and engine patches: https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark

## What I used

- Binary: `tf-qwen4-35b-a3b-dgx-spark-linux-aarch64-v1.2.tar.gz` from drowzeys release v1.2 (TensorFold 1.3.8)
- Profile: `fast`, the 320-tensor MXFP8 dense hybrid conversion made with `tensorfold/mx8_convert.py --shared`
- Launch: `PROFILE=fast PORT=8888 SERVED=Qwen4-35B-FP8` through `launch/tensorfold.sh` from tonyd2wild's repo
- Engine knobs from the launcher: `TF_FLASHNEXT_TABLE_WARM=1`, `TF_DFLASH_GRAPH=1`, `TF_Q35_DFLASH_ABSORB_BATCH=1`, `TF_FLASHNEXT_CHUNK_SOLO=16384`

The conversion verified 320/320 tensors, worst relative error 0.0279.

## Benchmark

```bash
python3 bench/bench.py --url http://127.0.0.1:8888 --model Qwen4-35B-FP8 \
  --prompt code --concurrency 1 --requests 3 --max-tokens 384 \
  --temperature 0.7 --no-thinking
```

Raw results are in `results/`.

## Notes

- This recipe is text-only. I did not deploy it for production because vision is required.
- The fast profile is a lossy MXFP8 conversion of dense projections. The upstream recipe reports quality gates but notes lower one-shot arithmetic accuracy without thinking.
- For the full fast-plus profile (about 125.5 tok/s suite mean in the upstream report), you need the `mxfp8-head-hc.diff` engine patch and a source rebuild. I did not finish that build.
- Credit the upstream projects in `CREDITS.md`.
