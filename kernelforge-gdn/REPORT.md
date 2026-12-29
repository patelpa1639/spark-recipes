# KernelForge `qwen_gated_delta` vs TensorFold FlashNext GDN kernels

Status: read-only investigation. No model server restart, no GPU benchmark, no TensorFold edits. No speedup is claimed.

Sources inspected:
- KernelForge local repo: `/Users/a180442/Documents/ChatGPT/Vmware/kernelforge` (`kernelforge/tasks.py`, `kernelforge/cuda/delta/*`, `kernelforge/benchmarks/qwen_bridge.cu`, `build_qwen.py`, `qwen_adapter.py`)
- TensorFold on Spark 1: `~/ai/Qwen4-35B-FP8-DGX-Spark/TensorFold` (`zig/kernels/cuda/flashnext_batch.cu`, `flashnext_gdn_lanes.cuh`, `zig/src/families/flashnext/cuda_batch_late.zig`, `cuda_batch_gdn_lanes.zig`, `cuda_heads.zig`, `cuda_gdn.zig`, `zig/tests/cuda/contract_flashnext_late.zig`, `contract_flashnext_lanes.zig`)
- Production model config: `/home/pranav/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/96ea0a85.../config.json`

## 1. Production shape and profile context

Qwen4-35B-A3B-FP8 (`qwen4_exp`, `qwen4_moe_text`) on Spark 1:
- 40 layers, `full_attention_interval=4`, so 30 linear-attention (GDN) layers and 10 full-attention layers.
- GDN geometry: `NK=16` key heads, `NV=32` value heads, `DK=DV=128`, `taps=4`.
- Two value heads share one key head: `hk = hv / (NV / NK)`.
- Default server config is TP1 (single Spark), so full-head kernels are used. `_h8` and `_h4` twins exist for TP2/TP4.
- `PROFILE.md` lists `fn_gdn_rows_late` + `fn_gdn_front_log_keep` at 4.7% of decode GPU time; the broader GDN group including lanes is about 6%.

Note: `contract_flashnext_late.zig` and `contract_flashnext_lanes.zig` hard-code `nv=48`, which matches `zig/src/families/flashnext/fixtures/config.json`, not the production Qwen4-35B config (`nv=32`). Any new harness must use the production config (`NK=16, NV=32`) rather than copying the contract constants.

## 2. KernelForge `qwen_gated_delta` contract

Signature:
```c
void launch_candidate(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const float* g, const __nv_bfloat16* beta, const float* state,
    __nv_bfloat16* y, float* next_state, float* workspace,
    int H, cudaStream_t stream);
```
Semantics and shape:
- Single decode step, `H=1..64` independent heads, `D=128`.
- `q,k,v,y` are bf16 `[H,128]`; `g` is fp32 `[H]` log-decay (`g<=0`); `beta` is bf16 `[H]`.
- `state` and `next_state` are fp32 `[H,128,128]`, row `i` is key dim, column `j` is value dim.
- Normalizes `q` and `k` inside the kernel: `rsqrt(sum(x*x)+1e-6)`, then `q /= sqrt(128)`.
- Update: `A=exp(g)*state`, `delta=beta*(v-k@A)`, `next_state=A+outer(k,delta)`, `y=q@next_state`.
- No GQA sharing, no multi-row loop, no ring log, no checkpoint, no PDL, no lanes batching.
- Validation is tolerance based: state abs error `<=2e-5`, y error `<=1e-6+0.004*abs(y)`.
- Built with `nvcc -std=c++17 -arch=sm_121 -O3` (default FMA contraction). Bench shape `(32,128,128)`, workspace capacity `256*H` floats.
- KernelForge's evaluation host defaults to `spark2` (`KERNELFORGE_SSH_HOST=spark2`), not the Spark 1 serving box.

## 3. TensorFold kernels

### `fn_gdn_rows_late` (closest analogue)
Signature:
```c
extern "C" __global__ void fn_gdn_rows_late(
    const float* qn, const float* log, const unsigned* ctl,
    int log_rows, int store_above,
    float* state_in, float* state_out, int rows, float* ys_out);
```
- Geometry: template `NK=16, NV=32, V_PER_WARP=4, WARPS=4`; launch grid `(NV=32, DV/16=8)`, block 128 threads. `_h8`/`_h4` twins for TP2/TP4.
- All chain inputs are fp32: `qn [rows,NK,DK]`, log `k [log_rows,NK,DK]`, log `v [log_rows,NV,DV]`, log `gb [log_rows,NV,2]`, state `[NV,DV,DK]`.
- `gb[0]` is already multiplicative decay `exp(-exp(a_log)*softplus(a+dt_bias))`; `gb[1]` is bf16-rounded `sigmoid(b)` stored as float.
- State layout is `[value_head, value_row j, key_col i]`, i.e. transposed relative to KernelForge `[head, key, value]`.
- `ys_out` is fp32 storage holding bf16-rounded values (`bf(warp_sum(o))`), not bf16 storage.
- Multi-row recurrence: applies `pending = ctl>>16` rows from ring slot `ctl&0xffff` first (no y readout), then `rows` window rows and writes y. Optional in-place checkpoint to `state_in` when `pending > store_above`; optional `state_out` end state. `log_rows=48`, `store_above=12` (0 for `nv<=8`).
- Uses PDL (`griddepcontrol.wait` / `griddepcontrol.launch_dependents`) to overlap with adjacent kernels.
- Compiled with `-O3 --fmad=false` (`zig/build/cuda_kernels.zig`), so rounding order is explicit and no FMA contraction occurs.
- Contract gate requires byte-identical output to `fn_gdn_rows_to` over pending rows and then window rows (`contract_flashnext_late.zig`).

### `fn_gdn_front_log_keep`
- Does conv + normalization + gate preparation, not the state recurrence.
- Inputs: bf16 projection `P [rows, PW]`, conv state `cs`, conv weights `cw`, fp32 `a_log`, `dt_bias`; outputs fp32 `qn`, fp32 `log`, and optional `keep_proj`/`keep_hist` copies. Grid `(rows, NK+NV)`, block 256.
- Fuses keep copies that would otherwise be D2D copies. Contract requires bit-equal to `fn_gdn_front`.
- No direct overlap with KernelForge's delta task beyond the normalization and decay/beta math.

### `fn_gdn_lanes_keep` / `front` / `chain` / `shift`
- Take a by-value `fn_lanes::Lanes` struct (1160 bytes: 16 lanes x 72 bytes + `n`), with `blockIdx.z` selecting the lane.
- `fn_gdn_lanes_chain` is a unified logged/unlogged multi-lane recurrence, bit-equal per lane to `fn_gdn_rows`, `fn_gdn_rows_to`, or `fn_gdn_rows_late`.
- `keep` copies projection rows and conv history; `front` runs conv/norm/gate per lane; `shift` shifts conv windows.
- Grid `(NV, v_blocks, n_lanes)`, block 128 (`64` for h8, `32` for h4). These batch multiple streams into one launch and are not single-step delta updates.

## 4. Direct reuse verdict

Direct reuse of KernelForge `qwen_gated_delta` is not possible. The existing task and its seed/ordered/columns kernels cannot be dropped into TensorFold, and TensorFold `fn_gdn_*` cannot be dropped into the existing KernelForge task.

Blocking mismatches:
1. ABI and launch: KernelForge is a host C function taking one stream, bf16 inputs, and one state pair. TensorFold is a `__global__` symbol with float qn/log/gb, ring `log` + `ctl`, checkpoint/store semantics, and PDL.
2. State layout and head mapping: KernelForge `[H, key, value]` with independent heads. TensorFold `[NV, value, key]` with 16 key heads shared across 32 value heads.
3. Precision: KernelForge normalizes bf16 q/k inside the kernel and outputs bf16 y. TensorFold consumes fp32 pre-normalized qn/kn from `fn_gdn_front_log_keep` and stores bf16-rounded y in fp32. Converting to KernelForge's bf16 inputs is lossy and breaks TensorFold's byte-exact contract.
4. Decay: KernelForge takes log decay `g` and applies `exp(g)`. TensorFold `gb[0]` is already `exp(...)`. An adapter must not exponentiate twice.
5. Multi-row state machine: TensorFold has pending rows, ring wrap, in-place checkpoint at `store_above`, optional `state_out`, and output suppression for pending rows. KernelForge handles one row and no checkpoint.
6. Exactness policy: TensorFold contracts require bit-equal bytes with `--fmad=false` and fixed reduction order. KernelForge scoring uses tolerances and default FMA contraction, so most accepted KernelForge candidates would fail TensorFold's contract even if numerically close.
7. Lanes ABI: `fn_gdn_lanes_*` use a large by-value struct and `blockIdx.z`; KernelForge harness has no equivalent task shape.

## 5. Recommended adapter and harness plan

Do not wrap the existing kernel. Create a new KernelForge task modeled on TensorFold's `fn_gdn_rows_late`, and reuse KernelForge's search loop against that task.

### Step A: New task `flashnext_gdn_rows_late`
- Add a task spec (separate local module or a new entry in `kernelforge/tasks.py`) with fixed geometry `NK=16, NV=32, DK=DV=128, LOG_ROWS=48, STORE_ABOVE=12` for the TP1 production case.
- Signature for search:
```c
void launch_candidate(
    const float* qn, const float* log, const unsigned* ctl,
    int log_rows, int store_above,
    float* state_in, float* state_out, int rows, float* ys_out,
    cudaStream_t stream);
```
- Export an `extern "C" fn_gdn_rows_late` wrapper for integration and contract testing. Add `_h8`/`_h4` variants only if TP2/TP4 matters.

### Step B: Cases and reference
- Reuse TensorFold contract input style: random fp32 qn `[rows,16,128]`, ring log with k `[48,16,128]`, v `[48,32,128]`, gb `[48,32,2]` with decay in `(0,1]` and bf16-rounded beta, `ctl = first | pending<<16` with `pending in {0,12,17}` and wrapping `first`, state `[32,128,128]`.
- Cover `rows in {1, 9, 32, 48}`, zero rows for flush, pending > store_above checkpoint case, and non-finite planted controls like the TensorFold contract.
- Paired reference: compile the exact TensorFold `fn_gdn_rows_late` baseline into the harness with `--fmad=false` and require byte equality. Keep a tolerance check only as an early screen, never as acceptance.
- Also add a short tolerance mode for quick search iterations, then gate finalists with the byte-exact paired reference.

### Step C: Build and bridge
- Build candidate with TensorFold-matching flags: `-std=c++17 -O3 -arch=sm_121 --fmad=false --cudart=shared -Xcompiler=-fPIC`.
- Add a thin bridge (like `qwen_bridge.cu`) that exposes the C launcher and a `kf_delta_uses_workspace`-style capability query. Do not reuse `build_qwen.py` unchanged because it is tied to the Qwen3.5-4B bridge and its default flags lack `--fmad=false`.
- Preserve PDL calls in any candidate that will be integrated; test PDL behavior separately from kernel math.

### Step D: Timing and integration gates
- Microbenchmark on Spark 2 (same sm_121 GB10 class) with L2 flush, at decode-realistic rows (1 to 8 for MTP/DFlash verify windows) and the 48-row worst case. Report per-call time and bytes moved (2 MiB state per layer per call plus q/k/v/g reads), not a claimed end-to-end gain.
- Integration gate on Spark 1: TensorFold contract check (`contract_flashnext_late` style, with production `nv=32`), then full-model greedy token hashes equal to main, then server A/B at 1 and 4 streams, then vision path check.
- Only after those pass, consider `fn_gdn_lanes_chain` as a second task using a device-table `Lanes` ABI or a flattened pointer table to avoid the 1160-byte by-value argument.

### Step E: `front_log_keep` and lanes
- `fn_gdn_front_log_keep` needs a separate task because it is conv + norm + gate, not recurrence. Do it only if `rows_late` work shows the group is worth splitting.
- `fn_gdn_lanes_*` should follow the same recurrence core once `rows_late` is validated; treat keep/front/shift as copy and prep kernels with their own byte-exact tests.

## 6. Risks

1. Bit-exact contract: TensorFold requires byte equality with `--fmad=false` and fixed warp reduction order. KernelForge tolerance search will drift unless byte equality is the acceptance metric.
2. Compile flags: KernelForge build flags omit `--fmad=false`; FMA contraction changes low bits and fails the contract.
3. Decay semantics: TensorFold `gb[0]` is multiplicative decay, not log decay.
4. Layout and GQA: state transpose `[NV,DV,DK]` vs `[H,DK,DV]` and 2:1 value-to-key head sharing.
5. Precision loss if bridging through bf16 q/k or bf16 y storage.
6. PDL removal: dropping `griddepcontrol` may hurt the surrounding decode pipeline even if the isolated kernel is faster. Preserve it.
7. Contract test mismatch: existing contract tests use `nv=48`; production is `nv=32`. Build the new harness from the production config.
8. Limited ceiling: GDN group is about 6% of decode GPU time, and `rows_late` is only part of that. Any end-to-end effect is bounded and must be measured at the server.
9. Evaluation host: KernelForge defaults to Spark 2; final parity and server A/B need Spark 1.
10. Lanes ABI and `_tab` variants add a second harness layer; do not assume `rows_late` changes automatically cover them.
11. `ys_out` is fp32 storage with bf16-rounded values; byte-exact checks must compare the fp32 container, not a bf16 conversion.

## 7. Expected effort (estimates, not measured)

| Piece | Effort |
|---|---:|
| New `flashnext_gdn_rows_late` task spec + cases + reference | 0.5 to 1 day |
| Byte-exact paired baseline, `--fmad=false`, PDL handling | 1 to 2 days |
| Standalone build bridge + Spark 2 microbench harness | 0.5 to 1 day |
| KernelForge search/screen runs | 1 to 3 days compute |
| TensorFold integration + contract + token-hash + server A/B | 1 to 2 days |
| `fn_gdn_lanes_chain` second task | +1 to 2 days |
| `fn_gdn_front_log_keep` separate task | +2 to 4 days |

Total for `fn_gdn_rows_late` alone: about 3 to 5 focused days. All GDN kernels: about 5 to 8 days. These are planning estimates.

## 8. Bottom line

KernelForge's `qwen_gated_delta` task cannot be reused directly. Its single-step, bf16, log-decay, key-major, tolerance-scored contract does not match TensorFold's multi-row, fp32-log, ring-buffered, byte-exact, PDL-enabled `fn_gdn_*` kernels. The practical path is a new KernelForge task and harness that mirror TensorFold's `fn_gdn_rows_late` ABI and exactness rules, with a thin build bridge and the full TensorFold contract and token-hash gates before any server measurement.
