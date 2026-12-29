# TensorFold Qwen4 FP8 / FlashNext CUDA: untried decode switches

Read-only inspection of TensorFold on Spark 1 (repo commit `9d5ad0d9143afea23876a37e557eddc2b4670fc4`,
2026-12-06) plus `docs/environment.md`, `docs/profiles.md`, `docs/optimization-ledger.md`,
`docs/recipes/flash-next-cuda.md`, `docs/receipts/`, and source in `zig/src/families/flashnext`,
`zig/src/cuda/qmmf*.zig`, and `zig/src/native/cuda_schedule.zig`.

No server restart, no benchmark, no write on Spark 1. No measured gains are claimed below; every
candidate needs a fresh-server A/B with token/reply equality and a vision smoke check.

Current tuned baseline assumed (from `recipes/qwen4-35b-a3b-fp8-tensorfold-mtp-warm/launch.sh` and
the task context):

```
TF_FLASHNEXT_TABLE_WARM=1 TF_FLASHNEXT_CHUNK_SOLO=16384
TF_FLASHNEXT_DRAFTS=15 TF_FLASHNEXT_DRAFTS_GREEDY=15
TF_MTP_TREES=1 TF_FLASHNEXT_CONFIDENCE=-0.5
plus upstream flags: TF_FLASHNEXT_KV_PAGES=256 TF_FLASHNEXT_KV_PAGES_ALL=0
TF_FLASHNEXT_GRAPH_TAIL=1 TF_FLASHNEXT_DECODE_GRAPH=1 TF_FLASHNEXT_WINDOW_GRAPH_PARITY=1
TF_FLASHNEXT_GATHER_EARLY=1 TF_FLASHNEXT_PREFILL_MTP_LEAN=1 TF_FLASHNEXT_GDN_CHAIN_TPR=0
TF_FLASHNEXT_WARM_AHEAD=1 TF_FLASHNEXT_FUSED_SPLIT=1 TF_FLASHNEXT_ATTN_LANES=1
TF_FLASHNEXT_DENSE_FP8=1 TF_FLASHNEXT_HC_FP8=1 TF_FLASHNEXT_HEAD_FP8=1
TF_FLASHNEXT_POOLED_FP8=1 TF_FLASHNEXT_MOE_DECODE_FP8=1 TF_QMMF_HALF_BN=1
TF_FLASHNEXT_CHUNK=4352 TENSORFOLD_PREFILL_SHARE=0.68
```

## Ranked untried candidates

| Rank | Exact switch | What it does | Source evidence | Upside / risk |
|---|---|---|---|---|
| 1 | `TF_FLASHNEXT_PLE_IO=mmap` | Picks the mapped PLE n-gram table reader instead of Linux's default positional-read (`pread`) reader. The checkpoint's PLE table is ModelOpt FP8, so this switch applies. A single-stream decode pass gathers PLE rows per token; with a 16-row draft window that is ~8*16 = ~128 distinct rows, which is `<= 256`, so `cuda_ple_gather` uses `parts = 1` (one host thread) and the `pread` path issues one positional read per distinct row. `mmap` reads the same bytes through the mapped table and the same FP8 LUT, avoiding those per-row syscalls. `TABLE_WARM=1` already warms the table into page cache. | `environment.md:298`, `environment_safe_rules.zig:15` (`mmap`/`pread`), `cuda_ple.zig:378-387` and `488-501`, `cuda_ple_gather.zig:41-45`, `cuda_ple_reader.zig:42-56`, `cuda_batch_state.zig:632-663`, `cuda_ple_fp8.zig:55-68`, `recipes/flash-next-cuda.md:74-76`. Checkpoint PLE shard is `F8_E4M3` shape `[1250028,128]`. | High qualitative upside (host-side per-round overhead, especially at 1 stream). Low risk: same row decode arithmetic and order; still verify replies/token hashes and both cold/warm prompt paths. Docs explicitly ask for served-token A/B before a performance claim. |
| 2 | `TF_QMMF_HALF_BELOW=129` | Lowers the block-count cutoff for the 32-column half tile in 16-row decode calls. With `TF_QMMF_HALF_BN=1` and a 48-SM GB10, the default cutoff is `2 * sms = 96`. The comparison is strict `<`, so `129` is the first value above 128. For the FP8G dense path with `TF_FLASHNEXT_FUSED_SPLIT=1`, `fs_half` uses `n_tiles_64 = ceil(N/64)`: N=8192 columns gives 128 tiles, so `129` moves q_proj, in_proj_qkv, and MTP q_proj from the 64-column fused form to the 32-column half fused form. It also enables the half tile for the non-fused N=8192 HC-up call (128 blocks at sk=1). Columns split, never K, so outputs keep their bits per docs. | `environment.md:77-78`, `qmmf_half.zig:23-26` and `46-49`, `qmmf.zig:170-173`, `622`, `1035-1040`, `cuda_prompt.zig:148-149` and `235`, `fused_split.zig:8` (`min_columns=2048`). Checkpoint shapes include q_proj/in_proj_qkv `[8192,2048]` and HC up `[8192,256]`. | Medium-high upside on the qmmf dense/FP8G share of decode. Low-medium risk: same bits by design, but doubles blocks per call and could help occupancy or add overhead; measure. If optional disk prompt cache is ever used, this threshold is part of Flash Next's CUDA persistence key (`docs/recipes/persisted-serving-keys.md:76`). |
| 3 | `TF_QMMF_HALF_BELOW=257` (or `340`) | Next tier above 256 blocks. With `FUSED_SPLIT=1`, main dense N=4096 and N=2048 calls already satisfy `fs_half` at the default 96 (64 and 32 tiles), so 257 may be a no-op or only affect a remaining 256-block non-fused path. Cheap check only if 129 helps or is neutral. | Same as rank 2. | Low-medium upside, low-medium risk. Do not go to lm_head-sized cutoffs (N=248320 has 3880 tiles); that changes the head kernel and is not a targeted decode win. |
| 4 | `TF_FLASHNEXT_SHARED_SIDE=0` | Turns off the default side-stream fork for the shared expert on decode/verify passes. With `0`, the shared expert runs after routed experts on the main stream instead of concurrently on a side stream. Same bits per source comment and docs. On a bandwidth-bound GB10, side-stream overlap could contend or could hide latency; this is a safe A/B. | `cuda_batch_side.zig:1-12` and `68-80`, `environment.md:258`. | Low upside, low risk. Revert if slower. |
| 5 | `TF_CUDA_SCHED=spin` | Sets `CU_CTX_SCHED_SPIN` on the primary CUDA context before it starts. Host wait scheduling only, no launch or arithmetic change. Driver `auto` already spins when the machine has more cores than active contexts, so on GB10 this may be a no-op; `yield`/`blocking` sleep and would likely add latency. | `environment.md:34`, `native/cuda_schedule.zig:1-22`, `native/cuda.zig:249`, `native/qwen4_cuda.zig:25`. | Low upside, low risk. Optional low-priority arm. |

## Already effectively on, already tested, or not single-stream

Key items, with the full enumeration in [untried-flags.md](untried-flags.md):

- `TF_FLASHNEXT_KEEP_LATE`: unset already means on (`cuda_lanes_load.zig:40-46`), so `=1` is a no-op and `=0` likely loses pending-row work.
- `TF_FLASHNEXT_WINDOW_CHECK=1`: already tried with `GREEDY_WIDE=8` with no gain. Receipt shows +15-16% only on copy-heavy prompts, level on ordinary code/chat; not a next step for normal decode.
- `TF_FLASHNEXT_READOUT_ROWS=128`: documented/receipt gain is 16-stream only; single-stream cells were within noise. Single-stream windows are already below the default 64-row tile cutoff (`late_rows=48`, `cuda_mtp.zig:86`, `cuda_batch_state.zig:196`).
- `TF_FLASHNEXT_FACT_ROWS`: NVFP4 prompt tiles only (`cuda_nvfp4_tile.zig:5-8`). This checkpoint's routed experts are `F8_E4M3`, not NVFP4.
- `TF_FLASHNEXT_GREEDY_WIDE`: shared-round width only; a lone stream is width 1 and already below default 4.
- `TF_FLASHNEXT_WINDOW_ROWS`: lowers the verify-window cap; raising it is capped by `round_rows=128`. Not an upside.
- `FZ_BATCH_MTP_CHAIN`, `FZ_BATCH_MTP_SERIAL`, `FZ_VERIFY_OVERLAP`, `FZ_SETTLE_SYNC`, `TF_FLASHNEXT_BATCH_GDN_WIDE`: Metal backend only (`backend.zig` imports `metal`; docs call out Metal for `BATCH_GDN_WIDE`).
- Default-on fusion/graph switches (`GDN_FUSED`, `HC_FUSE`, `WINDOW_GRAPH`, `LANE_PARTS`, `KEEP_INPASS`, `GPU_TOPK`, `GDN_LANES`, `BATCH_HEADS`, `SAMPLED_HEADS`, `FIRST_EARLY`): on by default or shared-round/prompt-only; turning off is unlikely to help single-stream decode.
- `TF_FLASHNEXT_PLE_IO=pread` is already the Linux default (`cuda_ple.zig:387`); only `mmap` is a change.
- Note doc/source drift: `docs/environment.md` lists `WINDOW_GRAPH_PARITY`, `DECODE_GRAPH`, `ATTN_LANES`, and `GATHER_EARLY` defaults as off, while source defaults them true and the recipe sets all four to 1. Also `qmmf_half.zig:18-20` says `HALF_BN` defaults off, while `apply` at line 46 reads it with default true; the recipe sets `TF_QMMF_HALF_BN=1` either way.

See [sweep-plan.md](sweep-plan.md) for 5 concrete next configs.
