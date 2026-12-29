# Short sweep plan: Qwen4 FP8 FlashNext CUDA single-stream decode

No benchmark was run and no server was restarted for this report. Use the existing restart harness
for each arm, fresh server per arm, baseline = current tuned recipe, and change only the listed env
delta. Keep vision enabled in every arm.

| Arm | Env delta from current tuned config | Why test it | Notes |
|---|---|---|---|
| A | `TF_FLASHNEXT_PLE_IO=mmap` | Rank 1. Single-stream decode PLE gather for a small window runs single-threaded and the Linux default `pread` does one positional read per distinct row. `mmap` reads the same FP8 table through mapped pages and LUT, avoiding per-row syscalls. `TABLE_WARM=1` already warms the table. | Low risk. Verify replies/token hashes, cold and warm prompt paths, and a vision request. |
| B | `TF_QMMF_HALF_BELOW=129` | Rank 2. Default cutoff is 96 on 48-SM GB10. Strict `<`; 129 is the first value above 128 tiles/blocks. Moves N=8192 FP8G dense calls (q_proj, in_proj_qkv, MTP q_proj) to the 32-column half fused form and enables half tile for N=8192 HC-up. | Same bits by design (columns split, never K), but occupancy changes; measure both code and prose. |
| C | `TF_QMMF_HALF_BELOW=257` | Rank 3. Checks the next block-count tier (256-block calls). With `FUSED_SPLIT=1`, main dense N=4096/2048 already use `fs_half` at 96, so this may be a no-op or small. | Run after B; skip if B clearly regresses and nothing else explains a benefit. Do not go to lm_head-sized cutoffs. |
| D | `TF_FLASHNEXT_PLE_IO=mmap` + `TF_QMMF_HALF_BELOW=129` | Combined test only if A and B are each neutral or better. Checks whether the two host/launch effects add. | Drop if either single arm regresses. |
| E | `TF_FLASHNEXT_SHARED_SIDE=0` | Rank 4 safe A/B. Runs shared expert after routed experts instead of a side stream. On bandwidth-bound GB10, side-stream overlap could contend; same bits per source. | Revert if slower. Low priority. |

Optional low-priority arm (only if host wait scheduling is suspected): `TF_CUDA_SCHED=spin`.
Default `auto` likely already spins on GB10, so this may be a no-op; avoid `yield`/`blocking`.

## Pass/fail checks for every arm

1. Server starts without env refusal and still logs vision enabled.
2. Same replies/token hashes as baseline for the fixed code and prose prompts at T=0.7 and T=0.
3. Vision smoke request returns the same answer as baseline.
4. Single-stream code T=0.7, prose T=0.7, code T=0.0; keep only if clearly better than baseline,
   not tied inside noise.
5. Check 4-stream aggregate does not regress badly; revert any arm that loses single-stream speed.
6. Remember: changing `TF_QMMF_HALF_BELOW` is part of Flash Next CUDA's persisted prompt-cache key if
   optional disk prompt cache is enabled (`docs/recipes/persisted-serving-keys.md:76`).

## Not in this sweep

- `TF_FLASHNEXT_WINDOW_CHECK=1`: already tested with `GREEDY_WIDE=8` with no gain; receipt says only
  copy-heavy prompts gain (+15-16%), ordinary code/chat level.
- `TF_FLASHNEXT_READOUT_ROWS=128`: 16-stream gain only, single-stream level.
- `TF_FLASHNEXT_KEEP_LATE=1`: already the loader default, so no-op.
- `TF_FLASHNEXT_FACT_ROWS`: NVFP4 prompt tiles only; checkpoint experts are FP8.
- Metal-only `FZ_*`/`BATCH_GDN_WIDE` and TP-only `SPLIT_DENSE`/`SHARD_HEAD`: not applicable.
