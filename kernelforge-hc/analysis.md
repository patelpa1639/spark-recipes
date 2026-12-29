# FlashNext hyper-connection CUDA kernel analysis (DGX Spark / GB10)

Read-only analysis of TensorFold at `9d5ad0d` on Spark 1 (`pranav@100.107.155.60`, `~/ai/Qwen4-35B-FP8-DGX-Spark/TensorFold`).
No server restart, no GPU benchmarks, no Spark 1 files modified.

Source copies pulled for reference: `src/`.
Profile inspected read-only: `/home/pranav/spark-ultra/prof/qwen4_decode.sqlite` (`qwen4_decode.nsys-rep`, 2026-12-29 15:16).
Served checkpoint config: `dims=2048`, `streams=4`, `wide=8192`, `low=256`, `layers=40`, `experts=256`, `slots=9`,
`shared_width=512` (interleaved shared gate+up `n=1024`), `HC_FP8=1` (`fp8g` HC weights), `DECODE_GRAPH=1`, `DRAFTS=15`, `MTP_TREES=1`.

## 1. Exact kernels, signatures, and launch shapes

Profile launch records (CUDA graph nodes; non-graph prefill launches add the rest):

| kernel | total / graph launches | grid (decode) | block | smem / regs | signature (source) |
|---|---:|---|---:|---:|---|
| `fn_hcn_upmix_norm_fp8g` | 13072 / 10174 | `128x1x1` (always; `ceil(M/16) * (2048/16)`, BM=16, D_TILE=16, NT=2) | 128 | 4352 B static / 61 | `(const bf16* ACT, const void* W, const float2* WS, const bf16* NORMED, bf16* MIXED, int M, int D)`; body `upmix_norm_decode_body<true,1,2>` in `flashnext_hcn.cuh` |
| `fn_hc_writeback_norm_slices_s4` | 6457 / 4934 | `Mx4x1` (`M` observed 1..9, most often 2) | 256 | 0 dyn / 48 | `(const bf16* H, bf16* HOUT, float* PSS, const float* BR, const bf16* INJ, long long RS, const float* SCALE, bf16* NORM, float eps, int WORLD)`; body `hc_writeback_norm_s4<4,8,4>` in `flashnext_hc.cu` |
| `tf_qmmf_hc_act_fp8g_16h` | 13651 / 10644 | `8x1x8` (N=256 mixer) or `9x1x8` (N=260 with inject), cluster `z=8`, SK=8, BM=16, BN=32, WN=4, WM=1, STAGES=4 | 128 | 16896 dyn / 40 | `(const bf16* x, const uchar* w, const uint8* bs, float scale, void* out, bf16* inj_out, int has_inj, int M, int N, int K, int SK, int npad, int ldx, int group)`; `qmmf_hc_act_body<FP8G,16,32,4,1,4>` in `qmmf.cu` / `qmmf_body.cuh` |
| `tf_qmmf_swiglu_fp8g_16` | 6461 / 5030 | `16x1x4` (BM=16, BN=64, WN=4, WM=1, STAGES=4, cluster `z=4`, SK=4; shared gate+up N=1024) | 128 | 25600 dyn / 48 | `(const bf16* x, const uchar* w, const uint8* bs, float scale, void* out, int M, int N, int K, int SK, int npad, int ldx, int group)`; `qmmf_swiglu_body<FP8G,16>` |
| `tf_route_logits_sk` | 6461 / 5030 | `1x17x4` (E=257, 16 rows x 16 experts x SK=4; cluster `z=4`; BM=16, BN=16, WARPS=2, STAGES=2, KC=128) | 64 | 17408 dyn / 40 | `(const bf16* X, int x_ld, const bf16* W, float* OUT, int M, int D, int E, int SK)`; `tf_router_mma::logits<2,2,128,1,false,false,true>` in `route_rows.cu` / `router_mma.cuh` |

Dispatch notes:
- `fn_hcn_upmix_norm_fp8g` is selected in `cuda_batch_hc.zig:110-136` when `skip_xsm`, `n < 128` (`upmix_max`), `up.k == 256`, `up.n == 2048`, `dims==2048`, `streams==4`; `bm_idx=0` for `n<=16`; `dtile = 16` when `sms < 128` (GB10 is 48 SMs).
- `fn_hc_writeback_norm_slices_s4` is selected in `cuda_glue.zig:785-819` when `mode==4`, `rows < max(64, sms)`; grid `(rows,4,1)`. The `mode==5` BF16 branch uses `fn_hc_writeback_norm_bf16_s4`; mode 2 uses `fn_hc_writeback_moe_s4`.
- `tf_qmmf_hc_act_fp8g_16h` is selected by `qmmf.zig:610-702` (`tryMatmulHcAct`): `bm=16`, `half16 = rows_t * ceil(n/64) * sk < half_below(96)` -> true (32<96), `use_q=null` because `prompt_sms<96`, so `si=0` half tile BN=32. Launch `grid.x = ceil(M/16)*ceil(n/32)`, `grid.z = sk = splitK(n,k)=8` for n=256/260, k=8192.
- `tf_qmmf_swiglu_fp8g_16` selected by `tryMatmulSwiGLU` (`qmmf.zig:707-796`) for `m<128`; `splitK(1024,2048)`: tiles=16, groups=32 -> `sk=4`; grid `16x1x4`.
- `tf_route_logits_sk` selected in `route_rows.zig:110-122` for `rows<=16`; GB10 `sms<96` -> `sk=4`; `E=experts_n+1=257` -> `grid.y=17`, `grid.z=4`.

## 2. Critical measurement correction: nsys shares include PDL wait

The user-provided percentages are exact shares of the **sum of all kernel intervals**
(`7696.67 ms` across prefill+decode in this capture):
- upmix `432.78/7696.67 = 5.62%`
- writeback slices `293.59/7696.67 = 3.81%`
- hc_act `279.86/7696.67 = 3.64%`
- swiglu `265.99/7696.67 = 3.46%`
- route logits `232.28/7696.67 = 3.02%`

But kernels are PDL dependent launches. Their recorded durations include time spinning at `qmm_frag::grid_wait()` for the predecessor. For decode graph nodes, the GPU busy union is `3071.16 ms` (vs `4570.32 ms` summed), and per-kernel average duration vs wait-before-predecessor-end is:

| kernel | avg duration | avg PDL wait | avg self work | graph self total | self / graph union |
|---|---:|---:|---:|---:|---:|
| `tf_qmmf_hc_act_fp8g_16h` | 19.81 us | 0.35 us | 19.46 us | 207.1 ms | **6.74%** |
| `fn_hcn_upmix_norm_fp8g` | 32.42 us | 18.89 us | 13.54 us | 137.7 ms | **4.48%** |
| `tf_qmmf_swiglu_fp8g_16` | 36.28 us | 8.53 us | 27.74 us | 139.5 ms | 4.54% (mostly overlapped) |
| `tf_route_logits_sk` | 35.40 us | 27.37 us | 8.03 us | 40.4 ms | **1.32%** |
| `fn_hc_writeback_norm_slices_s4` | 45.03 us | 43.00 us | 2.04 us | 10.1 ms | **0.33%** |

Concrete decode layer timeline (rows=5 example, us relative to writeback start):
```
-0.7 .. 39.2   qmmf_kernel (predecessor out_proj)
 0.0 .. 41.1   fn_hc_writeback_norm_slices_s4   (self only ~1.9 us; 39 us is grid_wait)
40.8 .. 57.2   tf_qmmf_hc_act_fp8g_16h
41.5 .. 69.6   fn_hcn_upmix_norm_fp8g            (starts PDL early, waits 16 us on hc_act)
42.3 .. 77.8   tf_route_logits_sk                (waits 27 us on upmix; self ~8 us)
77.6 .. 85.7   tf_route_topk_plan_ep_clear
78.0 .. 115.9  tf_qmmf_swiglu_fp8g_16            (overlaps routed MoE on another stream)
83.6 .. 244.2  fn_fp8_up_qq  / shared down       (routed MoE dominates)
...
```
Implications:
1. **`fn_hc_writeback_norm_slices_s4` is not a 3.8% target.** Almost all of its time is waiting on the preceding `qmmf_kernel`; its own work is ~2 us and ~0.3% of graph union. Standalone tuning cannot recover 3.8%.
2. **`tf_qmmf_hc_act_fp8g_16h` is the largest real HC cost** on the decode critical path (~6.7% of graph union), despite a 3.6% summed share.
3. **`fn_hcn_upmix_norm_fp8g`** is ~4.5% critical and has ~19 us of PDL wait available to hide its own weight prefetch.
4. **`tf_qmmf_swiglu_fp8g_16`** is mostly overlapped with routed experts; direct critical-path gain is near zero, though it may contend for SMs/L2/bandwidth during the overlap.
5. **`tf_route_logits_sk`** is ~1.3% critical, with ~27 us PDL wait available to prefetch its entire weight slice.

## 3. HBM bounds on GB10 (273 GB/s floor)

Weight bytes dominate; activations/normed rows are small (tens to ~160 KiB) and fit in the 24 MiB L2, though repeated x/NORMED reads across N tiles consume L2 bandwidth.

| kernel | weight + scale bytes | HBM floor @273 GB/s | avg self | self / floor |
|---|---:|---:|---:|---:|
| `tf_qmmf_hc_act_fp8g_16h` (N=260, K=8192 FP8G) | 260*8192 + 260*128*4 = 2.263 MB | 8.29 us | 19.46 us | 42.6% |
| `fn_hcn_upmix_norm_fp8g` (4*2048 x 256 FP8G) | 8192*256 + 8192*4*4 = 2.228 MB | 8.16 us | 13.54 us | 60.3% |
| `tf_qmmf_swiglu_fp8g_16` (1024 x 2048 FP8G) | 1024*2048 + 1024*32*4 = 2.228 MB | 8.16 us | 27.74 us | 29.4% |
| `tf_route_logits_sk` (257 x 2048 BF16) | 257*2048*2 = 1.053 MB | 3.86 us | 8.03 us | 48.0% |

Wave/SM imbalance on 48 SMs is a likely contributor:
- hc_act: 64 CTAs (N=256) or 72 (N=260) -> 16/24 SMs get 2 CTAs, rest 1 (1.33-1.5 CTAs/SM average, max 2).
- upmix: 128 CTAs -> 2.67 CTAs/SM; swiglu: 64 CTAs; route: 68 CTAs (17x4).

## 4. Ranked candidates

Ranked by realistic decode critical-path upper bound, respecting exactness (same fp32 accumulation order, no atomics, fixed split merge order) and GB10 bandwidth limits.

### 1. `fn_hcn_upmix_norm_fp8g`: prefetch all KG weight groups before `grid_wait()` (low risk, high leverage)

- **Observation:** upmix starts PDL-early ~0.7 us after hc_act starts and then waits ~18.9 us at `grid_wait()` for hc_act. Currently only `g=0` of `KG=4` is loaded before the wait (`flashnext_hcn.cuh:1243-1244`); `g=1..3` are prefetched one group ahead inside the compute loop after the barrier (`:1293-1298`). Its 2.125 MiB weights are 2.1 MB of HBM reads that could be issued while hc_act is still running (hc_act itself is latency-bound at ~42% of HBM floor, leaving spare bandwidth).
- **Change:** load all `NT*KG` uint4 weight words and `float2` scales into registers before `grid_wait()`; remove the in-loop prefetch/copy. Same loads, same FMA order, no arithmetic change. Draft: `patches/01-upmix-prefetch-all-kg.diff`.
- **Upper bound:** self 13.54 us vs 8.16 us HBM floor -> save at most 5.38 us/launch = **~1.8% of decode union** on a bandwidth-only bound; if PDL overlap hides the weight reads entirely behind hc_act's 19 us, the ceiling rises toward self minus ACT-quant/epilogue (~8-10 us/launch, **~2.5-3%**), assuming spare bandwidth during hc_act.
- **Risks:** register pressure 61 -> ~85 (still only 2-3 CTAs/SM on 48 SMs; verify 0 spills with ptxas), compiler scheduling across `grid_wait` (memory clobber should keep loads before it; verify SASS). Keep as new symbol or env-gated variant so main SASS is untouched for the A/B.
- **Also test (separate opt-in):** existing `_d8` variant (`NT=1`, 256 CTAs) on GB10; doubles warps for latency hiding but doubles ACT re-quant traffic (L2), so A/B only.

### 2. `tf_qmmf_hc_act_fp8g_16h`: early PDL release of writeback + test quarter-tile (16q) on GB10

- **Observation:** hc_act is the largest true HC critical-path kernel (19.46 us self, 2.2 MB weights, 42.6% of HBM floor, 64/72 CTAs on 48 SMs -> 16-24 SMs run 2 CTAs while others run 1). Its predecessor `fn_hc_writeback_norm_slices_s4` waits ~43 us on the previous `qmmf_kernel` and only calls `grid_launch()` near the end (`flashnext_hc.cu:353`), so hc_act's weight-first PDL prologue only overlaps ~0.3 us.
- **Change A (1 line, low risk):** move `qmmf_frag::grid_launch()` in `hc_writeback_norm_s4` before `grid_wait()` so hc_act starts immediately and its WFIRST prologue prefetches 3 of 16 weight groups (and scales) during the predecessor's 40 us wait; hc_act's own `grid_wait()` still holds its NORMED loads until writeback completes. Draft: `patches/04-writeback-early-grid-launch.diff`. Expected upper bound: hides ~19% of hc_act weights (~0.4 MB) -> ~1-2 us/launch, **~0.5-0.8% decode union**.
- **Change B (dispatch-only experiment, low risk):** enable the already-built `tf_qmmf_hc_act_fp8g_16q` (BM=16, BN=16, WN=2, block 64, smem 12.8 KB, same SK=8) on GB10 via `TF_QMMF_HC_ACT_Q_ANY_SM=1` (`patches/03-hc-act-16q-gb10-dispatch.diff`). Grid becomes `16x1x8=128` (N=256) or `17x1x8=136` (N=260): better SM balance (2-3 CTAs/SM, max 3 half-work CTAs vs max 2 full-work), at the cost of 2x NORMED L2 reads. Same per-output K accumulation order and cluster merge order -> expected bit-exact, but token-hash verification required.
- **Upper bound (both):** self 19.46 us vs 8.29 us floor -> theoretical **~3.9% decode union**; realistic combined **~1.5-2.5%**.
- **Risks:** Change A depends on PDL `launch_dependents`-before-`grid_wait` semantics on the installed driver; validate no deadlock and compare SASS/tokens. Change B changes block/tile shape (new dispatch), verify token hashes and register/SASS audit for the 16q kernel. Do not change SK (4/8) or split-K order, which would alter logits bits.
- **Later, higher effort:** deeper WFIRST staging (`STAGES=8` variant, 33.8 KB smem, preloads 7/16 groups) combined with Change A; do not go above 8 groups without checking cp.async group limits.

### 3. `tf_route_logits_sk`: 5-stage variant prefetches all SK=4 weights before `grid_wait()` (low risk, ~1%)

- **Observation:** route waits 27.4 us on upmix, then does ~8.0 us self work. With STAGES=2/KC=128, SK=4 has 4 K stages of 128 and the prologue preloads only 1 stage before `grid_wait()` (`router_mma.cuh:54-60`).
- **Change:** add `tf_route_logits_sk_s5` = `logits<2,5,128,1,false,false,true>`, smem `5*32*(128+8)*2 = 43520 B`, and env-gated dispatch `TF_ROUTE_SK_S5=1` for rows<=16 (GB10 uses SK=4, all 4 weight stages issued before `grid_wait()`; only X staging waits). Same K order and cluster merge order; no arithmetic change. Draft: `patches/02-route-sk-stages5.diff`.
- **Upper bound:** self 8.03 us vs 3.86 us HBM floor -> **~0.68% decode union**; with full W prefetch hidden behind upmix wait, post-wait self could be ~2 us -> **~0.8-1.0%**.
- **Risks:** higher smem (43.5 KB; grid 68 CTAs, max 2 CTAs/SM -> 87 KB/SM fits), verify cluster `s_part` reuse still fits (`s_part` is 1 KB at offset 0), SASS diff, token hashes. Do not change SK from 4 to 8 on GB10: it changes K partition summation order and risks token mismatch.

### 4. `tf_qmmf_swiglu_fp8g_16`: deep prefetch / STAGES=8 variant (optional, contention-dependent)

- **Observation:** 27.74 us self vs 8.16 us floor; waits ~8.5 us on topk_plan; preloads 3 of 8 weight stages with STAGES=4. But it runs concurrently with routed MoE (`fn_fp8_up_qq`/`fn_fp8_down_f32_q`), so it is off the direct critical path.
- **Change:** new symbol `tf_qmmf_swiglu_fp8g_16_s8` with STAGES=8 (smem 8*6400=51200 B), preloads 7/8 weight groups during wait; same arithmetic/order. Requires a new macro/instantiation in `qmmf.cu` (`TF_SWIGLU_MWS` style) and `qmmf.zig` load/dispatch.
- **Upper bound:** direct critical path ~0; indirect contention/SM-occupancy relief ≤ ~1%, hard ceiling 4.5% if fully serialized (not expected). Lower priority than 1-3.
- **Risks:** smem 51.2 KB (2 CTAs/SM = 102 KB fits), 64 CTAs on 48 SMs still imbalanced; measure only as A/B with routed MoE.

### 5. `fn_hc_writeback_norm_slices_s4`: do not optimize standalone

- **Observation:** 45 us recorded is 43 us PDL wait on predecessor `qmmf_kernel`; self is 2.04 us (~0.33% graph union). H is available before `grid_wait()` and could be prefetched with INJ (small ~0.1-0.2% gain), but standalone ceiling is well under the 3% bar.
- **Fusion considered and rejected as low-risk:** fusing writeback_norm into the predecessor generic `qmmf_kernel` epilogue would remove ~2 us/layer (~0.3-0.4% decode) but requires a bespoke epilogue for a shared matmul kernel; high risk for small prize. Fusing writeback into hc_act would recompute NORMED per N-tile (8-9x replication) and read 4x more H bytes; not worth it.

## 5. Other fusion/memory opportunities considered (not top candidates)

- **Pre-quantize ACT once for upmix:** each of 128 upmix CTAs re-quantizes the same ACT rows to 1x64 E4M3 in SMEM and re-reads ACT (at M=2, ~128 KiB L2 reads; at M=10 ~640 KiB). A producer-side ACT_Q/ACT_SC would remove per-CTA quant ALU and shrink ACT reads 2x, but hc_act's BN=32 tiles cannot produce a 64-column row-group max without cross-CTA reduction; a separate quant kernel adds a launch and ~3 us, erasing most of the gain at M<=10. Not low-risk.
- **Separate 4 inject columns from hc_act (N=260 -> 256):** removes the 9th BN=32 tile (72 -> 64 CTAs), but both grids have max 2 CTAs/SM (24 vs 16 SMs doubled), so critical latency is unchanged while adding a tiny kernel launch. Not worthwhile.
- **Fuse route logits with upmix or topk:** route needs the completed MIXED vector and upmix has a different grid (128 CTAs vs 68); fusing would require global synchronization/persistent kernel. Topk+plan already overlaps quant/clear before `grid_wait` (`tf_route_topk_plan_ep_clear`). High risk, not low-risk.
- **Fuse shared SwiGLU with shared down:** would eliminate `shared_act` write/read (M*512*2 bytes, tiny) and one launch, but couples a 64-CTA SwiGLU tile to a 2048-output down GEMV with K=512; high complexity and shared expert is already hidden behind routed MoE.
- **Exactness guardrails:** every patch above preserves K-ascending fp32 accumulation, fixed cluster slice merge order, and `rbf`/bf16 rounding points. Any dispatch/tile-shape change still requires greedy + seeded token hashes against main, per-kernel SASS diff, ptxas spill check, and the kernel-contract planted controls. No speedup is claimed here; nothing was built or measured on GPU.

## 6. Draft patches and notes

- `patches/01-upmix-prefetch-all-kg.diff` — `flashnext_hcn.cuh` FP8G upmix: prefetch all KG=4 weight/scale groups before `grid_wait()`.
- `patches/02-route-sk-stages5.diff` — `route_rows.cu` + `route_rows.zig`: new `tf_route_logits_sk_s5` STAGES=5 variant, env `TF_ROUTE_SK_S5=1`.
- `patches/03-hc-act-16q-gb10-dispatch.diff` — `qmmf.zig`: env `TF_QMMF_HC_ACT_Q_ANY_SM=1` to test existing 16q kernel on GB10 at M<=16.
- `patches/04-writeback-early-grid-launch.diff` — `flashnext_hc.cu`: move `grid_launch()` before `grid_wait()` in `hc_writeback_norm_s4` so hc_act can prefetch weights during the predecessor wait.
- `patches/05-swiglu-stages8-notes.md` — outline for optional STAGES=8 SwiGLU variant.
