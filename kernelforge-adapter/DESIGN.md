# KernelForge adapter design: `fn_hcn_upmix_norm_fp8g`

Status: read-only investigation plus local starter files. No GPU benchmark was run, the running
`qwen4-35b-a3b-fp8` container was not touched, and nothing on Spark 1 was modified. No speedup is claimed.

Investigated revisions:

- Local KernelForge: `/Users/a180442/Documents/ChatGPT/Vmware/kernelforge`
- Spark 1 TensorFold: `~/ai/Qwen4-35B-FP8-DGX-Spark/TensorFold` at git
  `9d5ad0d9143afea23876a37e557eddc2b4670fc4`
- Spark 1 toolchain: CUDA 13.0.88 (`V13.0.88`), target `sm_121`

## 1. How KernelForge currently compiles and verifies `eval --task`

Read: `kernelforge/tasks.py`, `kernelforge/holdout.py`, `kernelforge/evaluator.py`,
`kernelforge/anticheat.py`, `kernelforge/cuda/harness.cu`, `kernelforge/cuda/worker.sh`,
`kernelforge/config.py`, `kernelforge/cli.py`.

### Task contract (`tasks.py`)

`KernelTask` is a frozen dataclass with:

- `name`, `slug`, `title`, `signature`, `description`
- `bench_shape: tuple[int, ...]`
- `min_bytes_formula_desc`, `min_bytes`, `workspace`, `metric`

A task directory `kernelforge/cuda/<slug>/` must contain:

- `baseline.cu`: one candidate implementation, inserted into `namespace kf_candidate` in `harness.cu`
- `cases.cuh`: `run_cases(Bench &b)` and any CPU reference, inserted as `__TASK_CASES__`
- optional `seed.cu`: used by `sweep --seeds-dir` / `holdout.seed_code` for comparator `seed`

`KernelTask.source(code)` renders a single translation unit:

```
harness.cu includes: cuda_runtime.h, cuda_fp16.h, cuda_bf16.h, standard C++ headers
namespace kf_candidate { <candidate code> }
namespace kf_harness { <cases.cuh> }
main(seed, iters, flush_mib, quick)
```

The candidate contract is strict:

- exactly one `void launch_candidate(...)` definition
- at least one `__global__` kernel and a `<<<grid, block, smem, stream>>>` launch using `stream`
- no includes, no `#define` (only `#pragma unroll`), no `asm`/`__asm__`, no `namespace`,
  no `extern "C"`, no host I/O/allocation, no `cuda*` calls except launches and
  `cudaFuncSetAttribute`
- max 48,000 bytes of candidate source
- prompt also requires a scalar fallback and alignment checks because holdout/stress can offset
  pointers by one element

### `eval --task` flow

`cli.py` -> `evaluate_candidate(cfg, task, code, ...)`:

1. `audit_candidate(code)` screens source text (see constraints above).
2. `holdout.render(task, code, ...)` injects candidate code into `harness.cu`; `--paired` also injects
   `baseline.cu` as `namespace kf_baseline`; `--stress` injects alignment/placement cases from
   `holdout._EXTRA[task.slug]` (a new task must add an `_EXTRA` entry or `--stress` raises `KeyError`).
3. `evaluator._run_source` sends the rendered TU over SSH stdin to `worker.sh` on the target host
   (`KERNELFORGE_SSH_HOST`, default `spark2`; set to Spark 1 alias/IP explicitly for this work).
4. `worker.sh` writes `input.cu`, compiles in a read-only Docker container with:
   `nvcc -std=c++17 -O3 -arch=sm_121 --ptxas-options=-v -lineinfo -Xcompiler -fopenmp input.cu -o bench`
5. It fails closed if `nvidia-smi` GPU utilization is above 5%. It runs a short `quick` smoke pass
   (`./bench seed iters flush 1`) before the timed pass (`quick=0`).
6. `harness.cu` `Bench::exercise` checks:
   - guard bytes before/after every allocation
   - inputs unchanged
   - all output values validated by `cases.cuh` against a CPU reference
   - repeated launch determinism (alternating `0xFE`/`0xFF` output/scratch poison)
   - timed shape validation before timing; L2 flush kernel; CUDA event timing; optional AB/BA pairing
7. `evaluator` validates JSON metrics: `bench_shape == list(task.bench_shape)`,
   `min_bytes == task.min_bytes`, sample count, median/p95 recomputation, `achieved_gbps`.
8. Optional `--sanitizer` runs `compute-sanitizer` on the quick suite; `--stress` adds offset cases.

### `build_qwen.py` and `qwen_bridge.cu` are a different path

`build_qwen.py` builds `libkernelforge.so` from `qwen_bridge.cu` + `projection_dispatch.cu` +
`window.cu` + `torch_bridge.cu` for the Transformers Qwen3.5-4B benchmark (`qwen_adapter.py` via
`ctypes`). It is not used by `eval --task`. `qwen_bridge.cu` wraps `kf_qwen_gated_delta::launch_candidate`
and other Qwen3.5-4B adapters. It is useful as an example of a ctypes-exported adapter library, but it
does not compile arbitrary KernelForge tasks.

## 2. Target kernel: exact contract from TensorFold

Source files on Spark 1:

- `zig/kernels/cuda/flashnext_hcn.cu` (instantiations)
- `zig/kernels/cuda/flashnext_hcn.cuh` (`hcn::upmix_norm_decode_body`, lines ~1207-1450)
- `zig/src/families/flashnext/cuda_batch_hc.zig` (dispatch and launch config)
- `zig/src/families/flashnext/cuda_tile_kernels.zig` (symbol selection, `hcn_upmix_dtile`)
- `zig/src/families/flashnext/cuda_prompt_wt.zig` (dims and `denseFp8g` load)
- `zig/src/families/flashnext/cuda_projection.zig` (`denseFp8g` packing)

### Signature

```cpp
extern "C" __global__ void __launch_bounds__(128) fn_hcn_upmix_norm_fp8g(
    const __nv_bfloat16* __restrict__ ACT,      // [M, 256] bf16, row-major
    const void* __restrict__ W,                 // uint4* packed FP8G codes, 2 MiB
    const float2* __restrict__ WS,              // packed FP32 scales, 128 KiB
    const __nv_bfloat16* __restrict__ NORMED,   // [M, 4, D] bf16
    __nv_bfloat16* __restrict__ MIXED,          // [M, D] bf16 output
    int M, int D)
```

KernelForge-style launcher wrapper:

```cpp
void launch_candidate(const __nv_bfloat16* act, const uint4* w, const float2* ws,
                      const __nv_bfloat16* normed, __nv_bfloat16* mixed,
                      int M, int D, cudaStream_t stream)
```

No workspace. All shared memory is static: `SMEM_BYTES = BM*256 + BM*4*4` (4,352 B for BM=16;
17,408 B for BM=64). The body reuses it for `float part[4][BM][D_TILE]`.

### Real Qwen4-35B-A3B-FP8 dimensions

From Spark checkpoint `config.json` and `cuda_prompt_wt.zig`:

- `hidden_size / dims = 2048`
- `hc_count / streams = 4`
- `wide = streams * dims = 8192`
- `hc_lowrank / low / K = 256`
- `eps = 1e-6`
- `head_dim = 256`, `layers = 40`

`input_mix_weight_up.weight` in the checkpoint is BF16 `[8192, 256]`. TensorFold loads it through
`denseFp8g` (because `TF_FLASHNEXT_HC_FP8=1` by default): per output row and per 64-input group,
`amax` over 64 BF16 values, `scale = amax/448` (or `1.0` if `amax == 0`), E4M3 code =
`round_satfinite(value * 448/amax)`, then packed in `fp8.packCodes` order
`[npad/64][K/64][8][32][2][8]` bytes and scales in `[npad/64][K/64][64]` floats
(`WS` viewed as `float2`). `npad = ceil(8192/128)*128 = 8192`, so `W` is 2,097,152 bytes and `WS`
is 131,072 bytes. Note this is per-row/per-64-group scale packing from `denseFp8g`, not the
128x128 block-scale packing used by `fp8.packScales` for checkpoint FP8 linear layers.

### Computation

For each row `r < M`, output column `d < D`:

1. ACT row `[256]` is quantized on-chip in 4 groups of 64 to E4M3:
   `amax_g = max |ACT[r, 64g..64g+63]|`, `inv_g = amax_g > 0 ? 448/amax_g : 0`,
   `xscale[r,g] = amax_g * (1/448)`, code `= e4m3(ACT * inv_g)`.
2. For each stream `s in 0..3`, dot ACT (quantized) against packed weight row `s*D + d`
   with per-group weight scale `WS[(row/64)*KG*64 + g*64 + row%64]`; accumulate FP32 via
   `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`.
3. Epilogue per stream:
   `part[s] = rbf(__fmul_rn(rbf(fast_sig_(rbf(acc))), NORMED[r, s, d]))`,
   where `fast_sig_(x) = __fdividef(1, 1 + __expf(-x))`, `rbf` is round-to-BF16-then-float.
4. Sum `part[0..3]` in fixed order, multiply by `0.25f`, `rbf`, write `MIXED[r,d]` BF16.

Kernel uses `qmm_frag::grid_launch()` / `grid_wait()` PDL asm, `ldmatrix.sync.aligned...x4`,
`mma.sync...e4m3`, and `cvt.rn.satfinite.e4m3x2.f32` under `__CUDA_ARCH__ >= 890`.

### Launch configuration and real decode shapes

From `cuda_batch_hc.zig` and `cuda_tile_kernels.zig`:

- `hcn_upmix_dtile = 16` when SM count `< 128` (GB10 Spark has 48 SMs); `8` only when `sms >= 128`.
- For GB10 and `n = M < 128`:
  - `M <= 16`: `fn_hcn_upmix_norm_fp8g` (`MT=1, NT=2, BM=16`), grid `ceil(M/16)*(D/16)`,
    block 128. For `M=1, D=2048`: grid 128 CTAs.
  - `17 <= M <= 32`: `fn_hcn_upmix_norm_fp8g_32` (`MT=2, NT=2, BM=32`)
  - `33 <= M <= 127`: `fn_hcn_upmix_norm_fp8g_64` (`MT=4, NT=2, BM=64`)
- For `M >= 128` or non-native/unfused cases the dispatcher falls back to `nativeMatmul` + `hcDenseMix`.
- `_d8` / `_96_d8` variants are only loaded on `>= 128` SM GPUs, not GB10.
- Typical decode rows: single-stream `M=1` (with MTP/DFlash draft/verify windows varying by
  graph/step), multi-stream concurrency up to 16 rows per pass. The profile's
  `fn_hcn_upmix_norm_fp8g` (no suffix) is the `M <= 16` variant.

Traffic for timed `M=1, D=2048, K=256`:
`W 2,097,152 + WS 131,072 + ACT 512 + NORMED 16,384 + MIXED 4,096 = 2,249,216 bytes`.
The kernel reads 2 MiB of weights for one token, so it is bandwidth-dominated on GB10; any
candidate should reduce bytes or improve overlap, not just instruction count.

## 3. Cleanest adapter strategy

### Recommendation: Track A standalone harness first; Track B KernelForge registry second

**Track A (recommended for this kernel): standalone CUDA harness compiled against TensorFold
headers read-only.** Why:

- The exact kernel uses inline PTX (`mma`, `ldmatrix`, `cp.async`, `griddepcontrol`, `cvt...e4m3x2`),
  which KernelForge `audit_candidate` explicitly rejects.
- The exact kernel depends on `flashnext_hcn.cuh` and `common/{fold,glue_math,qmm_frag,fp_pairs,cp_async,reduce,vec}.cuh`.
  KernelForge `eval --task` is a single self-contained TU with no include path or extra headers.
- The exact weight layout is FP8G packed + `float2` scales; the standalone harness can link the real
  TensorFold body as the reference and compare bit-for-bit on real shapes without changing Spark.
- We can compile in `/tmp`/scratch on Spark 1 with `-I TensorFold/zig/kernels/cuda` without modifying
  TensorFold, and run only when the model server is not using the GPU (later, with permission).

Starter file: `hcn_upmix_harness.cu` plus `hcn_upmix_candidate.cu` (correctness stub). It:

- includes `flashnext_hcn.cuh` and launches `hcn::upmix_norm_decode_body<true,MT,2>` as the exact
  reference (`MT=1/2/4` matching GB10 dispatch)
- generates synthetic BF16 `[8192,256]` weights, quantizes/packs them exactly like `denseFp8g`
  (`f32_to_e4m3`, `code_index`, scale packing), and supports real shapes `M=1,7,16,17,32,33,64`
- computes an independent CPU reference (E4M3 quantized ACT, per-group scales, BF16 round points)
- validates candidate against exact TF reference output and reports bit-exactness / max error
- times with CUDA events, L2 flush, warmups, median; reports achieved GB/s from 2,249,216 bytes
- has no TensorFold writes and no server interaction.

**Track B (optional, if KernelForge search/training is needed): add a KernelForge task with a
portable CUDA-core contract.** It cannot host the exact TensorFold kernel without changing KernelForge
audit rules. It would register:

- task name `hcn_upmix_norm_fp8g`, slug `hcn_upmix`
- signature above, `bench_shape = (1, 2048, 256)`, `min_bytes = 2,249,216`
- `cases.cuh`: synthetic packed FP8G weights + CPU reference; test `M` edge cases and `D=2048`
- `baseline.cu`: scalar/vectorized CUDA-core implementation (no asm, no headers) that handles
  one-element pointer skew (KernelForge stress contract)
- add `_EXTRA["hcn_upmix"]` in `holdout.py`
- `workspace = "none (static shared memory only)"`

The KernelForge task is useful for searching CUDA-core rewrites (e.g. different vectorization,
weight-streaming, caching) but a CUDA-core implementation will likely lose to the existing W8A8
Tensor Core kernel on GB10; do not claim otherwise without measurement. If KernelForge must evaluate
the exact TensorFold kernel, a precompiled-library adapter path would be needed; that is not supported
by the current `eval --task` single-TU design and should not be hacked into `audit_candidate`.

## 4. Files in this directory

- `DESIGN.md`: this document.
- `VERIFICATION_PLAN.md`: staged correctness, timing, sanitizer, and full-model gating plan.
- `hcn_upmix_harness.cu`: standalone CUDA harness (reference TF body + CPU reference + timing).
- `hcn_upmix_candidate.cu`: scalar CUDA-core correctness stub to replace with candidates.
- `task_registration_sketch.py`: Python sketch for `KernelTask` spec, `cases.cuh`, and `baseline.cu`
  (not imported by KernelForge; copy/adapt into the repo if Track B is chosen).

## 5. Explicit unknowns / cannot verify now

- No GPU run was performed. We did not compile (no local `nvcc` on this Mac) and did not run on
  Spark 1. Compile errors in starter files are possible and must be checked first on Spark.
- Exact distribution of `M` per decode pass under MTP/DFlash/concurrency 1..16 is not measured here.
  `M=1` is the primary shape; `M<=16` uses the target symbol; `M>16` uses `_32`/`_64` variants.
- Whether the running server was launched with the exact TensorFold commit `9d5ad0d...` is inferred
  from the source tree; container image could differ. `docker inspect` was not run.
- Whether `TF_FLASHNEXT_HC_FUSE` is on in the running container is not verified (source default is on).
- Whether `TF_NATIVE_FP_DECODE` is enabled in the Spark build is not verified; the FP8G path does not
  use `fp8pair_hcn_` (it uses `mma.sync...e4m3` directly), so this likely does not affect this kernel.
- The CPU reference tolerance in the harness is a starter value and must be calibrated against the
  exact TF reference on GPU; only the TF reference comparison is expected to be bit-exact for the
  same kernel body.
- No full-model token-hash gate, no server A/B, no speedup claim. Those require a patched TensorFold
  build and a GPU/model-server window.
