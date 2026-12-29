# X / Twitter Post Drafts

## Main post

I tuned Qwen4-35B-A3B-FP8 on a single NVIDIA DGX Spark (GB10) with TensorFold and got it from ~65 to ~95 tok/s single-stream while keeping vision and 512K context.

Recipe, benchmark harness, raw JSON, and nsys decode profile are public:

https://github.com/patelpa1639/spark-recipes

Two recipes in the repo:
- Vision FP8 MTP: 90 to 96 tok/s code, 89 to 93 prose, 200 tok/s at 4 streams
- Text-only NVFP4 fast: 106 tok/s code sampled, 125 tok/s greedy, 217 at 4 streams

Built on TensorFold, Mia's AI Lab, tonyd2wild, drowzeys, and RadixArk. Credits in the repo.

KernelForge kernel patch is still in progress. Profile and plan are in the repo. Not claiming a kernel speedup yet.

## Short version

DGX Spark recipe drop:

Qwen4-35B-A3B-FP8 + TensorFold, vision on, 512K context
65 -> 95 tok/s single-stream
200 tok/s at 4 streams
Raw results + nsys profile + benchmark harness

https://github.com/patelpa1639/spark-recipes

## Thread follow-up ideas

1. What moved the needle: `TF_FLASHNEXT_TABLE_WARM=1`, MTP trees, drafts 15, confidence -0.5, chunk solo 16384.
2. What did not: DFlash2 slower on FP8, share 0.9 worse, draft nodes 16 no gain, PLE mmap no gain, half-below 129 no gain.
3. What's next: KernelForge adapter for TensorFold FlashNext kernels, starting with hyper-connection and expert projection kernels.
4. Credit: TensorFold, Mia's AI Lab, tonyd2wild, drowzeys, RadixArk.
