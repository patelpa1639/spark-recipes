# Verification plan: `fn_hcn_upmix_norm_fp8g` adapter

Status: plan only. Nothing here was run on the GPU. The running
`qwen4-35b-a3b-fp8` container on Spark 1 was not stopped, restarted, or used for benchmarks.

## Gate 0: static review (done)

- Read TensorFold `flashnext_hcn.cu`, `flashnext_hcn.cuh` (`upmix_norm_decode_body`),
  `cuda_batch_hc.zig`, `cuda_tile_kernels.zig`, `cuda_prompt_wt.zig`, `cuda_projection.zig`,
  `fp8.zig`, `qmmf.cu`/`qmmf_body.cuh`.
- Confirmed real checkpoint shape `input_mix_weight_up.weight` is BF16 `[8192, 256]` and is
  quantized at load by `denseFp8g` to per-row/per-64-group FP8G codes + FP32 scales.
- Confirmed GB10 dispatch: `hcn_upmix_dtile=16` (48 SMs), `fn_hcn_upmix_norm_fp8g` for `M<=16`,
  `_32` for `17..32`, `_64` for `33..127`; grid `ceil(M/BM)*(D/16)`, block 128.
- Confirmed KernelForge `eval --task` single-TU/audit constraints; exact TF kernel cannot pass
  `audit_candidate` (inline PTX + TensorFold headers).

## Gate 1: compile-only on Spark 1 (no GPU execution)

Use a scratch directory, never write inside TensorFold:

```bash
ssh -o BatchMode=yes -i ~/.ssh/codex_spark_ed25519 pranav@100.107.155.60 '
  mkdir -p /tmp/kf-hcn-upmix &&
  cp /path/to/hcn_upmix_harness.cu /path/to/hcn_upmix_candidate.cu /tmp/kf-hcn-upmix/ &&
  cd /tmp/kf-hcn-upmix &&
  /usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_121 \
    -I$HOME/ai/Qwen4-35B-FP8-DGX-Spark/TensorFold/zig/kernels/cuda \
    --ptxas-options=-v -lineinfo \
    hcn_upmix_harness.cu hcn_upmix_candidate.cu -o hcn_upmix_harness
'
```

Check:

- compile succeeds with CUDA 13.0.88, `sm_121`
- ptxas registers / spills / smem for reference and candidate
- no TensorFold file changed (`git -C TensorFold status --short` stays clean)
- `ldd`/runtime dependency check optional

Do not run the binary while the model server is active. If GPU timing is needed later, coordinate a
maintenance window or use a separate idle GPU slot; KernelForge's `worker.sh` fails closed at
`utilization.gpu > 5%`.

## Gate 2: standalone correctness (GPU window required)

Run harness with a small iteration count first, then full cases:

```bash
cd /tmp/kf-hcn-upmix
./hcn_upmix_harness 1234 0 64 1     # quick M=1, no timing
./hcn_upmix_harness 1234 50 64 0    # all shapes + timed M=1
```

The harness checks, for each case:

1. Synthetic BF16 `[8192,256]` weights are quantized and packed with the same per-row/per-64
   E4M3 + scale layout as `denseFp8g`.
2. CPU reference agrees with exact TensorFold `hcn::upmix_norm_decode_body<true,MT,2>` within a
   starter tolerance (`5e-2 + 5e-2*abs`). If this fails, suspect packing/scale-index bug before
   suspecting the kernel.
3. Candidate agrees with exact TF reference within starter tolerance (`2e-2 + 2e-2*abs`) and reports
   `cand_tf_max_abs`, `cand_tf_max_rel`, `cand_tf_exact_pct`, `cand_tf_bit_exact`.
4. Shapes: `M=1,7,16,17,32,33,64` at `D=2048`, plus one skewed-pointer case `M=5` for the
   KernelForge-style alignment contract. Padded rows (`M` not multiple of 16/32/64) are covered.

For an exact TF-as-candidate comparison, temporarily make `launch_candidate` call
`launch_tf_reference` and require `cand_tf_bit_exact == true` on all shapes. This verifies harness
packing and launch dispatch before trying any new candidate.

## Gate 3: sanitizers

In a GPU window, run the candidate through compute-sanitizer with the quick shape:

```bash
compute-sanitizer --tool memcheck --error-exitcode 97 ./hcn_upmix_harness 1234 0 64 1
compute-sanitizer --tool initcheck --error-exitcode 97 ./hcn_upmix_harness 1234 0 64 1
compute-sanitizer --tool synccheck --error-exitcode 97 ./hcn_upmix_harness 1234 0 64 1
compute-sanitizer --tool racecheck --racecheck-detect-level info --error-exitcode 97 ./hcn_upmix_harness 1234 0 64 1
```

Check guard-free buffer use (standalone harness uses plain `cudaMalloc`; KernelForge harness adds
guards), no out-of-bounds W/WS indexing for padded M, no race on shared `xq` / `smem`.

## Gate 4: timing protocol (only after correctness passes)

- Use CUDA events around one launch, warm up >= 5, iterate >= 35 (use 100 for stability).
- Flush L2 with a buffer larger than measured L2 (64 MiB default; confirm with KernelForge
  `roofline` probe or device query).
- Run AB/BA paired if comparing against TF baseline or another candidate.
- Report median and p95 microseconds and achieved GB/s using
  `bytes = 2,097,152 (W) + 131,072 (WS) + M*(512 + 16,384 + 4,096)`:
  - `M=1`: 2,249,216 bytes
  - `M=16`: 2,585,088 bytes
- Treat `M=1` as the primary decode shape, and separately report `M=16/32/64` because
  the dispatcher changes kernel variant and weight reuse changes.
- Do not claim a speedup until paired measurements are recorded and reproducible.

## Gate 5: KernelForge integration (Track B, optional)

If registering `hcn_upmix` in `kernelforge/tasks.py`:

1. Add `KernelTask` entry from `task_registration_sketch.py`.
2. Add `kernelforge/cuda/hcn_upmix/baseline.cu` and `cases.cuh` from the sketch.
3. Add `_EXTRA["hcn_upmix"]` in `kernelforge/holdout.py` (required for `--stress`).
4. Run local static checks: `python -m py_compile` on the sketch; run
   `python -c "from kernelforge.anticheat import audit_candidate; ..."` on `BASELINE_CU`
   and any candidate.
5. Run `kernelforge eval --task hcn_upmix_norm_fp8g` with `KERNELFORGE_SSH_HOST` pointing at
   Spark 1, in a GPU maintenance window, plus `--stress`, `--paired`, and sanitizers.
6. Remember: candidate audit forbids inline PTX/asm, so TensorFold's actual W8A8 Tensor Core kernel
   cannot be submitted through `eval --task`; Track B searches CUDA-core implementations only.

## Gate 6: full-model gate (not done; cannot verify without server restart)

Any winning candidate must be ported into a patched TensorFold build (not done here) and pass:

1. Exact harness parity on real checkpoint weights and real captured activations from a decode step.
2. Greedy token hashes equal to current TensorFold on a fixed prompt suite (single stream and 4/16
   concurrent streams).
3. Vision path non-regression if vision is enabled.
4. Server A/B single-stream and 4-stream speed, measured in a controlled maintenance window.
5. No regression on other `M` buckets (`_32`, `_64`) or fallback path `M>=128`.

## What cannot be verified now

- Compilation of the starter files (no local `nvcc`; Spark GPU is owned by the running server).
- Numeric tolerance between CPU reference and exact TF kernel (needs GPU run).
- Whether real checkpoint weight values produce edge cases (all-zero groups, large scales) that
  synthetic normal weights do not; add a real-weight extraction case later (read-only checkpoint
  slice, no server restart).
- Actual per-pass `M` distribution and whether `TF_FLASHNEXT_HC_FUSE`/`TF_NATIVE_FP_DECODE` are
  set in the running container (docker inspect not run).
- Any speedup, bandwidth improvement, or token-hash equality claim.
