# Optional: tf_qmmf_swiglu_fp8g_16_s8 (STAGES=8)

Not drafted as a full diff because this kernel is mostly hidden behind routed MoE on decode.

Current: `TF_SWIGLU` macro in `qmmf.cu:235-246` instantiates `qmmf_swiglu_body<MODE, BM>` with fixed
`BN=64, WM=1, WN=4, STAGES=4`; for shared width 512, `w_gu.n=1024`, K=2048, SK=4 -> K slice 512 -> 8 groups
of 64; WFIRST prologue issues `STAGES-1=3` weight stages before `grid_wait()` and hides only 3/8 of W behind
the preceding `tf_route_topk_plan_ep_clear` wait (~8.5 us in profile).

Sketch:
1. `qmmf.cu`: add `qmmf_swiglu_body_s<MODE, BM, STAGES>` or template STAGES parameter on `qmmf_swiglu_body`
   and instantiate `tf_qmmf_swiglu_fp8g_16_s8` with `STAGES=8`.
2. `qmmf.zig`: smem for 8 stages = `8 * ((16*64*2 + 64*64 + 64*4 + 127)/128*128)` = `8 * 6400 = 51200 B`;
   add load + `allowDynamicShared(51200)` and env-gated selection (`TF_QMMF_SWIGLU_S8=1`) for `m<=16`.
3. Exactness: K-ascending accumulation and cluster SK=4 merge order are unchanged; only prefetch depth changes.
4. Risks: 51.2 KB smem (2 CTAs/SM = 102 KB fits GB10); 64 CTAs on 48 SMs still 1.33 CTAs/SM imbalance;
   gains are contention-dependent because swiglu overlaps routed MoE. Only worth A/B if routed MoE shows
   measurable slowdown during the overlap window.
