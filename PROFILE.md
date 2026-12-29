# Qwen4-35B-FP8 Decode Profile on GB10

Captured with Nsight Systems 2025.3.2 inside the TensorFold container:

```bash
nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  -o /prof/qwen4_decode tensorfold-native serve ...
```

One streaming code request, 384 output tokens, tuned MTP config. Report: `qwen4_decode.nsys-rep` (not committed because it is 7 MB; capture locally with the command above).

## Top kernels by total GPU time

| Kernel | Share | Instances | Notes |
|---|---:|---:|---|
| `tf_qmmf::qmmf_kernel<3,16,64,1,4,4,0,0,0>` | 13.5% | 5,137 | decode projection / MoE path |
| `fn_fp8_up_qq` | 11.6% | 3,360 | routed expert up projection |
| `fn_fp8_down_f32_q` | 8.6% | 6,581 | routed expert down projection |
| `tf_qv_attention72` | 8.2% | 27 | attention / prefill-heavy |
| `fn_hcn_upmix_norm_fp8g` | 5.6% | 13,072 | hyper-connection upmix + norm |
| `fn_fp8_up_w1_qq` | 5.0% | 3,101 | routed expert up |
| `tf_qmmf_shared_fp8g16_half` | 4.6% | 6,461 | shared expert projection |
| `fn_hc_writeback_norm_slices_s4` | 3.8% | 6,457 | hyper-connection writeback |
| `qmmf_kernel<3,16,32,1,4,4,1,0,1>` | 3.7% | 6,461 | shared / dense projection |
| `qmmf_kernel<3,16,64,1,4,4,0,0,1>` | 3.6% | 2,200 | dense projection |
| `tf_qmmf_hc_act_fp8g_16h` | 3.6% | 13,651 | hyper-connection activation |
| `tf_qmmf_swiglu_fp8g_16` | 3.5% | 6,461 | SwiGLU |
| `tf_qmm::qmm_kernel<32,16,64,...>` | 3.4% | 579 | dense projection |
| `tf_route_logits_sk` | 3.0% | 6,461 | MoE routing |
| `fn_gdn_rows_late` + `fn_gdn_front_log_keep` | 4.7% | 7,560 | Gated DeltaNet |
| `tf_route_topk_plan_ep_clear` + `fn_row_topk` | 1.5% | 7,187 | MoE top-k |

## Observations

- Decode is dominated by projection and MoE kernels, not attention. The top 4 decode projection/expert kernels are about 42% of total time.
- Hyper-connection kernels are about 10% combined.
- Gated DeltaNet is about 6% combined.
- GB10 is bandwidth-bound, so kernel edits need to reduce bytes moved or launches, not just instructions.
- First candidates for KernelForge: `fn_hcn_upmix_norm_fp8g`, `fn_hc_writeback_norm_slices_s4`, `tf_qmmf_hc_act_fp8g_16h`, and `fn_fp8_up_qq` / `fn_fp8_down_f32_q`.

## Status

Profile captured and analyzed. No kernel patch applied yet. Next step is an isolated KernelForge harness for one of the hyper-connection or expert projection kernels with exact-output checks and full-model token-hash gating.
