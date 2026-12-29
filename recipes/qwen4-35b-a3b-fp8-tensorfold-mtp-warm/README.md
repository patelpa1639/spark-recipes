# Qwen4-35B-A3B-FP8 on DGX Spark, TensorFold MTP tuned

Vision-capable single-Spark recipe. This is a tuning layer on top of Mia's AI Lab's Qwen4-35B-FP8-DGX-Spark TensorFold recipe.

## Result

Measured on one NVIDIA DGX Spark (GB10, 121 GiB unified memory, driver 580.178.04, CUDA 13.0), `max_tokens=384`, thinking on, 3 runs per cell:

| Metric | Original MTP baseline | This tuned config |
|---|---:|---:|
| Code, T=0.7 | 65 to 73 tok/s | **90 to 96 tok/s** |
| Prose, T=0.7 | 51 to 66 tok/s | **89 to 93 tok/s** |
| Code, T=0.0 | 86 to 98 tok/s | **99 to 101 tok/s** |
| 4-stream aggregate | 133 tok/s | **200 tok/s** |
| Draft acceptance | 52 to 59% | 62 to 69% |
| TTFT, short prompt | ~0.04 s | ~0.04 s |

About 45 to 50% faster single-stream and about 50% faster at 4 streams than the original MTP baseline.

Vision is enabled: 50 images per request, 512K context, 16 parallel streams, FP8 KV cache, 16 GiB prompt cache.

## Tuned flags

The upstream recipe already sets most of these; the tuning overrides are marked.

```bash
# unchanged from upstream recipe
TF_FLASHNEXT_GATHER_EARLY=1
TF_FLASHNEXT_GDN_CHAIN_TPR=0
TF_FLASHNEXT_FUSED_SPLIT=1
TF_FLASHNEXT_DENSE_FP8=1
TF_FLASHNEXT_DECODE_GRAPH=1
TF_FLASHNEXT_HC_FP8=1
TF_FLASHNEXT_HEAD_FP8=1
TF_FLASHNEXT_MOE_DECODE_FP8=1
TF_QMMF_HALF_BN=1
TF_FLASHNEXT_CHUNK=4352
TF_FLASHNEXT_PREFILL_MTP_LEAN=1
TF_FLASHNEXT_POOLED_FP8=1
TENSORFOLD_MEMORY_RESERVE_GIB=4
TF_FLASHNEXT_KV_PAGES=256
TF_FLASHNEXT_KV_PAGES_ALL=0
TF_FLASHNEXT_WARM_AHEAD=1
TF_FLASHNEXT_ATTN_LANES=1
TENSORFOLD_PREFILL_SHARE=0.68
TF_FLASHNEXT_GRAPH_TAIL=1
TF_FLASHNEXT_WINDOW_GRAPH_PARITY=1

# tuning overrides
TF_FLASHNEXT_TABLE_WARM=1
TF_FLASHNEXT_CHUNK_SOLO=16384
TF_FLASHNEXT_DRAFTS=15
TF_FLASHNEXT_DRAFTS_GREEDY=15
TF_MTP_TREES=1
TF_FLASHNEXT_CONFIDENCE=-0.5
```

## What moved the needle

- `TF_FLASHNEXT_TABLE_WARM=1`: warms the n-gram table rows into page cache after load. Biggest single gain.
- `TF_MTP_TREES=1` plus higher draft counts and `TF_FLASHNEXT_CONFIDENCE=-0.5`: better acceptance and tokens per round.
- `TF_FLASHNEXT_CHUNK_SOLO=16384`: lowers prefill TTFT on longer prompts.

## What did not help here

- DFlash2 drafter on the FP8 checkpoint: about 78 to 88 tok/s, slower than tuned MTP.
- `TF_FLASHNEXT_CONFIDENCE=-0.2`: much worse.
- MTP trees off: about 90 / 84 tok/s, slower.
- `TENSORFOLD_PREFILL_SHARE=0.9`: much worse.
- `TENSORFOLD_PREFILL_SHARE=0.4`: roughly tied, slightly better prose in one run, not a clear win.
- `TF_DRAFT_NODES=16`: no gain.
- NVFP4 fast/fast-plus: faster on text (106 tok/s sampled code, 125 tok/s greedy code) but the TensorFold NVFP4 build has no vision, so not usable for this recipe.

## Launch

Use the upstream recipe to build the `tensorfold:source` image and download the model first:

https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark

Then run `./launch.sh` from this folder. Adjust `HF_CACHE`, `MODEL_SNAPSHOT`, `IMAGE`, or `PORT` if your paths differ.

## Benchmark

```bash
python3 bench/bench.py --url http://127.0.0.1:8888 --model Qwen4-35B-FP8 \
  --prompt code --concurrency 1 --requests 3 --max-tokens 384 --temperature 0.7
```

Raw results are in `results/`.

## Caveats

- This is a tuning layer, not a new engine or model. Credit upstream work as listed in the repo root `CREDITS.md`.
- Single-stream numbers vary with prompt entropy. Sampled code/prose is around 90 to 96 tok/s, not a guaranteed 120.
- The upstream recipe's quality checks should be rerun for your own build. My runs are speed measurements, not a full quality evaluation.
- Keep the model, image, and driver versions pinned. Different TensorFold builds can change token hashes and acceptance.
