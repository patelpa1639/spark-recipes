# Untried environment switches from docs/environment.md

Scope: Qwen4-35B-A3B-FP8 served by Flash Next CUDA, single-stream decode, vision enabled.
Baseline is the tuned recipe in the task context. Read-only inspection, no measurements.

## A. Untried switches that plausibly affect single-stream CUDA decode

| Variable | Accepted value / default | Effect and source evidence | Status |
|---|---|---|---|
| `TF_FLASHNEXT_PLE_IO` | `mmap` or `pread`; unset is `pread` on Linux, `mmap` elsewhere (`environment.md:298`, `environment_safe_rules.zig:15`). | Selects PLE n-gram table reader for ModelOpt tables (`cuda_ple.zig:378-387`). Checkpoint PLE shard 0 is `F8_E4M3` `[1250028,128]`, so the ModelOpt branch runs. `pread` does positional reads per distinct row (`cuda_ple_reader.zig:42-56`); `mmap` uses the mapped table and LUT (`cuda_ple.zig:495-500`, `cuda_ple_fp8.zig:55-68`). For decode windows with `<=256` items, gather uses one thread (`cuda_ple_gather.zig:41-45`). Decode gathers rows through `cuda_batch_state.zig:632-663`. | **Untried. Rank 1. Candidate value: `mmap`.** |
| `TF_QMMF_HALF_BELOW` | Whole nonnegative block count; default 96, or `2 * SMs` when `TF_QMMF_HALF_BN=1` (`environment.md:77-78`, `qmmf_half.zig:23-26`). | Cutoff for 32-column half tiles in 16-row decode calls (`qmmf.zig:622`, `1038-1040`; `qmmf_half.zig:46-49`). On 48-SM GB10 default is 96. Strict `<`. With `FUSED_SPLIT=1`, N=8192 columns have 128 tiles and need cutoff `>=129` to take the half fused form; non-fused N=8192 HC-up has 128 blocks and also needs `>=129`. Columns split, never K, per docs, so outputs keep bits. | **Untried. Rank 2/3. Candidate values: `129`, then `257`.** |
| `TF_FLASHNEXT_SHARED_SIDE` | `0` or `1`; default on (`environment.md:258`, `cuda_batch_side.zig:1-12`). | Decode/verify pass forks shared expert to a side stream when on; `0` runs it after routed experts on the main stream. Same bits per source comment. Applies on rank 0 single GPU non-prompt pass (`cuda_batch_side.zig:68-80`). | **Untried as `=0`. Rank 4 safe A/B.** |
| `TF_CUDA_SCHED` | `auto`, `spin`, `yield`, `blocking`; unset is driver `auto` (`environment.md:34`). | Sets primary-context host wait schedule before context start (`native/cuda_schedule.zig:1-22`; applied in `native/cuda.zig:249`, `native/qwen4_cuda.zig:25`). Host scheduling only. `auto` already spins when CPU cores > active contexts, so `spin` may be a no-op on GB10; `yield`/`blocking` likely worse. | **Untried. Rank 5 low priority.** |
| `TF_FLASHNEXT_WINDOW_CHECK` | `0` or `1`; default off (`environment.md:278`). | Boot self-check widens lone-stream copy window from 32 to up to 48 rows (`cuda_lanes_load.zig:111-124`, `cuda_mtp.zig:90-126`). Receipt `docs/receipts/flashnext-copy-window/README.md` shows +15-16% only on copy-heavy prompts, level on ordinary code/chat. Task context says `GREEDY_WIDE=8+WINDOW_CHECK=1` was already tested with no gain. | **Effectively tested. Only revisit for copy-heavy workloads.** |
| `TF_FLASHNEXT_KEEP_LATE` | `0` or `1`; unset leaves loader choice (`environment.md:261`). | Loader default is on (`late_on = (lateWanted() orelse true)` in `cuda_lanes_load.zig:40-46`). Controls pending DeltaNet rows log for drafting streams (`cuda_mtp_draft.zig:155-167`, `cuda_batch_late.zig`). | **Already on by default. `=1` no-op; `=0` likely loses.** |
| `TF_FLASHNEXT_GPU_TOPK` | `0` or `1`; default on (`environment.md:251`). | Sampled draws use GPU top-k candidates; `0` downloads whole score rows (`cuda_mtp_draw.zig:1-22`). | **Default on. `=0` likely slower.** |
| `TF_FLASHNEXT_GDN_FUSED` | `0` or `1`; default on (`environment.md:253`). | Lone-stream pass uses one kernel per value head; `0` restores three launches (`cuda_gdn_fused.zig:9-12`). | **Default on. `=0` likely slower.** |
| `TF_FLASHNEXT_HC_FUSE` | `0` or `1`; default on (`environment.md:259`). | Fuses hyper-connection writeback with read-out normalize; `0` restores two launches (`cuda_batch_hc.zig:1-17`). | **Default on. `=0` likely slower.** |
| `TF_FLASHNEXT_WINDOW_GRAPH` | `0` or `1`; default on in source (`environment.md:246`, `cuda_window_graph.zig:19-22`). | Window graphs; `0` launches every pass eagerly. | **Default on. `=0` likely slower.** |
| `TF_FLASHNEXT_READOUT_ROWS` | Whole rows; default 64, `0` never (`environment.md:279`). | HC read-out uses row kernels below cutoff (`cuda_chunk.zig:39-43`, `cuda_batch.zig:265`). Single-stream windows are below 64 rows (`late_rows=48`), so already on row kernels. Receipt `docs/receipts/flashnext-readout-rows/README.md`: gain is 16-stream only, single-stream within noise. | **Not single-stream useful.** |
| `TF_FLASHNEXT_WINDOW_ROWS` | Whole rows; default round rows, capped (`environment.md:277`). | Caps verify window rows at `min(env_rows, round_rows=128, chunk)` (`cuda_lanes.zig:503`, `cuda_mtp.zig:137`). Lowering hurts window capacity; raising is capped. | **No upside.** |
| `TF_FLASHNEXT_GREEDY_WIDE` | Whole round width; default 4 (`environment.md:276`). | Only shared-round drafting width (`cuda_lanes_draft.zig:38-41`); single stream width is 1, already under default 4. | **No single-stream effect. Tested `8` no gain.** |
| `TF_FLASHNEXT_FIRST_EARLY` | `0` or `1`; default on (`environment.md:250`). | Sends a drafted stream's first token before first drafts (`cuda_mtp.zig:36-42`). First-token latency only, not steady decode. | **Not steady decode.** |
| `TF_FLASHNEXT_LANE_PARTS` | `0` or `1`; default on (`environment.md:248`). | Fixed-size lane buffers reused across streams vs allocating each (`cuda_lanes_load.zig:51-52`). Allocation policy, not decode arithmetic. | **Not a decode speed candidate.** |
| `TF_FLASHNEXT_GDN_LANES` | `0` or `1`; default on (`environment.md:255`). | Shared pass with `>=2` lanes runs GDN lanes in one launch (`cuda_batch_gdn_lanes.zig:1-25`). Single-stream not affected; default on. | **Not single-stream.** |
| `TF_FLASHNEXT_BATCH_HEADS` | `0` or `1`; default on (`environment.md:256`). | Shared round drafts streams in one batched head pass (`cuda_lanes_draft.zig:8-11`). Single-stream not affected. | **Not single-stream.** |
| `TF_FLASHNEXT_SAMPLED_HEADS` | `0` or `1`; default on (`environment.md:257`). | Shared round sampled streams join batched head (`cuda_lanes_draft.zig:14-16`). Receipt shows single-stream ~0-1% level, multi-stream gains. | **Not single-stream.** |
| `TF_FLASHNEXT_PROFILE` | `0` or `1`; default off (`environment.md:271`). | Profiling diagnostics (`cuda_batch_kernels.zig:370`). | **Diagnostic only, not a speed switch.** |
| `TF_FLASHNEXT_VERIFY_HOST_LOGITS` | `0` or `1`; default off (`environment.md:272`). | Verification/check path (`cuda_batch_state.zig:223`). Slower check. | **Diagnostic/check only.** |
| `TF_FLASHNEXT_FACT_ROWS` | Whole rows; default 64 (`environment.md:282`). | NVFP4 prompt-tile cutoff (`cuda_nvfp4_tile.zig:5-8`). This checkpoint's experts are FP8, not NVFP4. | **Not applicable.** |
| `TF_FLASHNEXT_PROMPT_BF16`, `TF_FLASHNEXT_READOUT_FUSED` | flags; default on (`environment.md:245,260`). | Prompt-pass paths (`cuda_batch_kernels.zig:244`, `readout_fused.zig:1-9`). | **Prompt only.** |
| `TF_FLASHNEXT_CHUNK`, `TF_FLASHNEXT_CHUNK_SOLO`, `TF_FLASHNEXT_PREFILL_MTP_LEAN` | prompt/prefill settings (`environment.md:280-281,273`). | Prompt chunking and prompt MTP lean path. Already set (`4352`, `16384`, `1`). | **Prefill only / already set.** |
| `TF_FLASHNEXT_SPLIT_DENSE`, `TF_FLASHNEXT_SHARD_HEAD` | flags; default on/off (`environment.md:264-265`). | Two-rank dense split and head sharding (`cuda_dense_split.zig`, `cuda_head.zig`). | **TP only, single GPU no effect.** |
| `TF_FLASHNEXT_PROMPT_EXPERT_TILE` | `0`, `1`, `2`; default 0 (`environment.md:291`). | NVFP4 prompt gate-up/down tile path (`cuda_batch_kernels.zig:217`). | **Prompt only and NVFP4 only.** |
| `TF_FLASHNEXT_LOAD_THREADS` | 1-32; default 8 (`environment.md:292`). | Load packing threads (`cuda_modelopt_threads.zig`). | **Load only.** |
| `TF_FLASHNEXT_PROMPT` | `rows` only (`environment.md:285`). | Rows-path tool/check (`cuda_rows.zig:197`). | **Tool/prompt path only.** |
| `TF_FLASHNEXT_TEMPERATURE`, `TOP_P`, `TOP_K`, `SEED`, `REPEAT` | sampling/tool settings (`environment.md:293-297`). | Sampling defaults/seed; `REPEAT` only read by `cuda_mtp_check.zig:113`. | **Sampling/tool only, not decode speed.** |
| `TF_FLASHNEXT_DRAFT_HEAD` | `bf16` or `affine4`; default `affine4` (`environment.md:286`). | Draft head row format (`cuda_mtp_load.zig`). `affine4` already active; task says `bf16` was tested worse/no gain. | **Default already active; tested.** |
| `FZ_BATCH_MTP_CHAIN`, `FZ_BATCH_MTP_SERIAL`, `FZ_VERIFY_OVERLAP`, `FZ_SETTLE_SYNC` | flags (`environment.md:288-290`). | Read in Flash Next Metal backend `backend.zig:76-80` (`import metal`; `FZ_SETTLE_SYNC` creates a Metal fence). | **Metal-only. Exclude.** |
| `TF_FLASHNEXT_BATCH_GDN_WIDE` | flag default off (`environment.md:252`). | Documented Metal batch segments. Source `engine_load.zig:183` is Metal engine path. | **Metal-only. Exclude.** |
| `TF_FLASHNEXT_SCALE_INDEX`, `TF_FLASHNEXT_GROUPED_ROWS` | (`environment.md:142-143`). | Explicitly Flash Next on Metal. | **Metal-only. Exclude.** |
| `TF_FLASHNEXT_KV_PAGE_TEST` | page size (`environment.md:283`). | Kernel page test (`cuda_pages.zig:94`). | **Test only.** |
| `TENSORFOLD_CHECKPOINT_SHA256` | 64 hex (`environment.md:299`). | Checkpoint digest at load. | **Load only.** |
| `TENSORFOLD_PREFILL_SHARE` | share (`environment.md:300`). | Already `0.68`; task says `0.4`/`0.9` tested worse/no clear gain. | **Already tuned/tested.** |

## B. Other docs/environment.md CUDA switches considered and excluded

| Variable | Why not a single-stream decode candidate |
|---|---|
| `TF_QMMF_HALF_BN` | Already `1` in the recipe. Enables FP4/FP8/FP8G half tiles; `TF_QMMF_HALF_BELOW` is the untried threshold. |
| `TF_CUDA_SEGMENTS` | Flash Next CUDA open refuses `segments != 1` (`cuda_lanes_load.zig:29`). |
| `TF_CUDA_CARVEOUT`, `TF_CUDA_CARVEOUT_*` | KV memory placement/capacity, not decode throughput. |
| `TF_CUDA_POOL_AFTER_WARMUP` | Ineligible: requires one-rank paged serve with `--prompt-cache-gib 0` and without `--slide` or vision (`environment.md:40`). Current recipe has vision and `--prompt-cache-gib 16`. |
| `TF_GRAPH_CACHE` | No reader in `zig/src/families/flashnext` or `zig/src/native` Flash Next path; only TP config/Inkling2 references found. |
| `TF_QWEN_PDL` | Only Qwen3.5/Qwen3.8 (`zig/src/families/qwen3_5/cuda_pdl.zig`); not Flash Next. |
| `TF_QWEN35_ATTN_ALL_ROWS`, `TF_QWEN_DECODE_W2`, `TF_Q35_GROUP_PROJ`, `TF_QWEN_KEEP_LATE`, `TF_QWEN_LAZY_SAVE*`, `TF_QWEN_KV_*` | Qwen3.5/3.8 families only, not Flash Next (`qwen3_5/`). |
| `TF_QWEN_DRAFT_FULL_HEAD`, `TF_QWEN_GRAPH_STATS`, `TF_DFLASH_GRAPH`, `TF_DFLASH_QL_SPAN`, `TF_DSPINE_WINDOW` | DFlash2/DSpine drafter paths; current recipe uses MTP, not DFlash2. |
| `TF_MTP_BATCH` | Default on; `0` keeps one stream at a time; multi-stream only. |
| `TF_MTP_TREES`, `TF_NO_TREES`, `TF_DRAFT_NODES` | Current best already uses `TF_MTP_TREES=1`; task says trees off and `TF_DRAFT_NODES=16` tested worse/no gain. |
| `TF_EXPLAIN`, `TF_TIMING`, `TF_STARTUP_RECEIPT`, `TF_CUDA_PREFILL_TRACE`, `TENSORFOLD_DEVICE_CHECK` | Diagnostics/startup checks/prefill trace only. |
| `TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS`, `TF_PROMPT_INTERMEDIATE`, `TF_CACHE_EVICT`, `TF_CACHE_WHY` | Prompt-cache retention/policy/TTFT, not steady decode throughput. |
| `TENSORFOLD_CUDA_KERNELS`, `TF_FLASHNEXT_OWNED` | Captured-kernel-set comparison/diagnostic; not tuning. |
| `TF_MTP_DRAFTS` | SenseNova-Loop MTP path; Flash Next uses `TF_FLASHNEXT_DRAFTS` (`cuda_lanes_load.zig:104`). |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | Already `4` in recipe; memory admission only. |
| All `TF_GLM_*`, `TF_DSV41_*`, `TF_INK*`, `TF_GEMMA4_*`, `TF_NEMOTRON_*`, `TF_Q27_*`, `TF_SLIDE_*`, `TF_LORA_*`, `TF_TP_*`, `TF_ROCE_*`, `TENSORFOLD_*` IO/pull/server vars | Other families, TP/transport, server/IO policy; not Qwen4 Flash Next single-GPU decode. |

## C. Source-only switches not in the docs table (checked, no new candidate)

`TF_FLASHNEXT_DENSE_FP8`, `TF_FLASHNEXT_HC_FP8`, `TF_FLASHNEXT_HEAD_FP8`,
`TF_FLASHNEXT_POOLED_FP8`, `TF_FLASHNEXT_MOE_DECODE_FP8` are already set to `1` in the recipe.
`TF_FLASHNEXT_BATCH_DRAWS` defaults on (`cuda_draw_batch.zig:15-18`) and is a shared/TP draw reduction
path; turning it off is not expected to help single-stream decode. `TF_FLASHNEXT_TP_WINDOW_GRAPH`,
`TF_FLASHNEXT_IPC_AR`, `TF_FLASHNEXT_IPC_PUSH` are TP-only. `TF_FLASHNEXT_LOOP_*` require a loop adapter
and change the model, not a serving speed switch. `TF_FLASHNEXT_REPEAT_CACHE` is prompt-cache policy.
`TF_FLASHNEXT_GROUPED_ROWS`, `TF_FLASHNEXT_SCALE_INDEX`, `FZ_*` engine knobs are Metal paths.
