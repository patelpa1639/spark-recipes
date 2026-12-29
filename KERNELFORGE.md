# KernelForge Plan for the Vision Recipe

Status: profiling, plan, and first draft build attempt. No TensorFold kernel patch has been verified yet. Do not label the vision recipe "KernelForge optimized" until a patch passes exactness and server A/B checks.

First attempt: patched `qmmf.zig` with the GB10 quarter-tile dispatch (`TF_QMMF_HC_ACT_Q_ANY_SM=1`). The first build panicked at startup because the new env var was not registered in `environment.zig`; after registering it, the patched binary served requests. Result: 89.4 tok/s code and 85.4 tok/s prose at T=0.7, slower than the baseline 90 to 96 / 89 to 93. The patch was rejected and rolled back. Live service is back on the tuned FP8 container.

## Why this is not a one-evening patch

KernelForge's current benchmark tasks cover six fixed operations (`fused_gqa_decode_attn`, `fused_moe_topk_router`, `fused_online_softmax_ce`, `fused_rmsnorm_rope`, `fused_swiglu_quant`, `qwen_gated_delta`).

TensorFold's Qwen4 FP8 hot path uses its own FlashNext CUDA kernels in `zig/kernels/cuda`. To use KernelForge on them, we need a task adapter:
- exact kernel source and launch shape from TensorFold
- standalone CUDA harness with real decode shapes
- reference output check
- GB10 timing with bandwidth accounting
- full-model token-hash gate after any candidate wins

## Targets from the nsys decode profile

| Kernel | Share of GPU time | Candidate idea |
|---|---:|---|
| `tf_qmmf::qmmf_kernel` decode variants | 13.5% | tune tile/BN/occupancy for Qwen4 decode shapes |
| `fn_fp8_up_qq` | 11.6% | reduce bytes or fuse with routing/SwiGLU |
| `fn_fp8_down_f32_q` | 8.6% | fuse activation or writeback |
| `tf_qv_attention72` | 8.2% | attention layout / prefill share |
| hyper-connection kernels (`fn_hcn_upmix_norm_fp8g`, `fn_hc_writeback_norm_slices_s4`, `tf_qmmf_hc_act_fp8g_16h`) | ~10% combined | fuse launches, reduce reads/writes |
| Gated DeltaNet kernels | ~6% combined | try KernelForge `qwen_gated_delta` ideas first, then port |

## First experiment

Start with the hyper-connection group or GDN because the kernels are smaller and easier to isolate than the main MoE projection kernels. Gate every candidate on:
1. bit-exact output on the harness
2. full-model greedy token hashes equal to current TensorFold
3. server A/B single-stream and 4-stream speed
4. no regression on vision path

## Honest note

The best vision recipe in this repo is tuned with flags only. KernelForge kernel work is the next step, not a finished result.
