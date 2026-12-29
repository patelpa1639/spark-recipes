"""Sketch only: how to register a KernelForge task for fn_hcn_upmix_norm_fp8g.

This file is not imported by KernelForge. It records the exact KernelTask
fields and starter CUDA files if Track B (portable CUDA-core task) is chosen.
The exact TensorFold kernel cannot pass audit_candidate because it uses inline
PTX (mma/ldmatrix/cvt/griddepcontrol) and TensorFold headers; use the standalone
harness in this directory for exact-kernel work.
"""

TASK_SPEC = {
    "name": "hcn_upmix_norm_fp8g",
    "slug": "hcn_upmix",
    "title": "FlashNext HC upmix and norm",
    "signature": (
        "void launch_candidate(const __nv_bfloat16* act, const uint4* w, "
        "const float2* ws, const __nv_bfloat16* normed, __nv_bfloat16* mixed, "
        "int M, int D, cudaStream_t stream)"
    ),
    "description": (
        "Real Qwen4-35B-A3B-FP8 hyper-connection read-out. ACT is bf16 [M,256]. "
        "W is FP8G packed E4M3 codes [npad/64][4][8][32][2][8] bytes for a "
        "[4*D,256] weight (D=2048 -> 2 MiB), with per-row/per-64-input FP32 scales "
        "WS packed as [npad/64][4][64] floats viewed as float2 (128 KiB). Quantize "
        "each ACT row in four 64-element groups to E4M3 (scale amax/448). For each "
        "row and d<D, compute four stream dots against weight rows s*D+d using the "
        "packed codes and scales, apply rbf(sigmoid(acc))*NORMED[row,s,d] per stream, "
        "sum the four streams in order, multiply by 0.25, round to bf16 and write "
        "MIXED[row,d]. NORMED is bf16 [M,4,D]. No workspace. Output may not alias "
        "inputs. M and D are positive; D is a multiple of 16; K=256 is fixed. "
        "Include a scalar fallback for unaligned pointers."
    ),
    "bench_shape": (1, 2048, 256),
    "min_bytes_formula_desc": "W_codes + W_scales + M*(2*K + 2*4*D + 2*D)",
    "min_bytes": 2249216,  # M=1, D=2048, K=256
    "workspace": "none (static shared memory only)",
    "metric": "max absolute output error",
}

# Insert this call into kernelforge/tasks.py::_SPECS, and add
# _EXTRA["hcn_upmix"] in kernelforge/holdout.py for --stress.
KERNEL_TASK_CALL = '''    KernelTask(
        "hcn_upmix_norm_fp8g",
        "hcn_upmix",
        "FlashNext HC upmix and norm",
        "void launch_candidate(const __nv_bfloat16* act, const uint4* w, const float2* ws, "
        "const __nv_bfloat16* normed, __nv_bfloat16* mixed, int M, int D, cudaStream_t stream)",
        "Real Qwen4-35B-A3B-FP8 hyper-connection read-out. ACT is bf16 [M,256]. "
        "W is FP8G packed E4M3 codes [npad/64][4][8][32][2][8] bytes for a [4*D,256] "
        "weight (D=2048 -> 2 MiB), with per-row/per-64-input FP32 scales WS packed as "
        "[npad/64][4][64] floats viewed as float2 (128 KiB). Quantize each ACT row in "
        "four 64-element groups to E4M3 (scale amax/448). For each row and d<D, compute "
        "four stream dots against weight rows s*D+d using the packed codes and scales, "
        "apply rbf(sigmoid(acc))*NORMED[row,s,d] per stream, sum the four streams in "
        "order, multiply by 0.25, round to bf16 and write MIXED[row,d]. NORMED is bf16 "
        "[M,4,D]. No workspace. Output may not alias inputs. M and D are positive; D is "
        "a multiple of 16; K=256 is fixed. Include a scalar fallback for unaligned pointers.",
        (1, 2048, 256),
        "W_codes + W_scales + M*(2*K + 2*4*D + 2*D)",
        2249216,
        "none (static shared memory only)",
        "max absolute output error",
    ),
'''

# Save as kernelforge/cuda/hcn_upmix/baseline.cu. Passes audit_candidate:
# no asm, no includes, no defines, no namespace, scalar loads for skew safety.
BASELINE_CU = r'''
__device__ __forceinline__ float hcn_e4m3_to_float(uint8_t c) {
    const int s = (c >> 7) & 1;
    const int e = (c >> 3) & 15;
    const int m = c & 7;
    float v;
    if (e == 0) v = ldexpf(static_cast<float>(m), -9);
    else if (e == 15 && m == 7) v = __int_as_float(0x7fc00000);
    else v = ldexpf(1.0f + static_cast<float>(m) / 8.0f, e - 7);
    return s ? -v : v;
}

__device__ __forceinline__ uint8_t hcn_f32_to_e4m3(float val) {
    const uint32_t bits = __float_as_uint(val);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 128u);
    const float a = fabsf(val);
    if (a >= 448.0f) return static_cast<uint8_t>(sign | 126u);
    if (a < 0.0009765625f) return sign;
    if (a < 0.015625f) {
        const uint32_t m = static_cast<uint32_t>(rintf(a * 512.0f));
        return static_cast<uint8_t>(sign | (m > 8u ? 8u : m));
    }
    const uint32_t abits = bits & 0x7fffffffu;
    const int exp_f32 = static_cast<int>(abits >> 23) - 127;
    const uint32_t mant = abits & 0x7fffffu;
    const uint32_t lsb = (mant >> 20) & 1u;
    const uint32_t round_inc =
        (((mant & 0xfffffu) > 0x80000u) || (((mant & 0xfffffu) == 0x80000u) && lsb == 1u)) ? 1u : 0u;
    const uint32_t rounded = (static_cast<uint32_t>(exp_f32 + 7) << 3) | (mant >> 20);
    const uint32_t out = rounded + round_inc;
    return static_cast<uint8_t>(sign | (out > 126u ? 126u : out));
}

__device__ __forceinline__ size_t hcn_code_index(int row, int k, int kg) {
    const int t = row / 64;
    const int a = (row % 64) / 8;
    const int rlow = row % 8;
    const int g = k / 64;
    const int kin = k % 64;
    const int h = kin / 32;
    const int q = kin % 32;
    const int bhi = q / 16;
    const int low = q % 16;
    const int blo = (low < 8) ? (low & 1) : (2 + ((low - 8) & 1));
    const int t4 = (low < 8) ? (low >> 1) : ((low - 8) >> 1);
    const int b = 4 * bhi + blo;
    const int lane = 4 * rlow + t4;
    return (((((static_cast<size_t>(t) * kg + g) * 8 + a) * 32 + lane) * 2 + h) * 8 + b);
}

__global__ void hcn_upmix_baseline_kernel(const __nv_bfloat16* act,
                                          const uint8_t* codes,
                                          const float* scales,
                                          const __nv_bfloat16* normed,
                                          __nv_bfloat16* mixed,
                                          int M, int D) {
    const int r = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    __shared__ float xq[256];
    if (threadIdx.x < 4) {
        const int g = threadIdx.x;
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) {
            const float v = __bfloat162float(act[static_cast<size_t>(r) * 256 + g * 64 + i]);
            amax = fmaxf(amax, fabsf(v));
        }
        const float inv = amax > 0.0f ? 448.0f / amax : 0.0f;
        const float xsc = amax * (1.0f / 448.0f);
        for (int i = 0; i < 64; ++i) {
            const float v = __bfloat162float(act[static_cast<size_t>(r) * 256 + g * 64 + i]);
            xq[g * 64 + i] = hcn_e4m3_to_float(hcn_f32_to_e4m3(v * inv)) * xsc;
        }
    }
    __syncthreads();
    if (r >= M || d >= D) return;
    const int kg = 4;
    float part[4];
    for (int s = 0; s < 4; ++s) {
        const int row = s * D + d;
        float acc = 0.0f;
        for (int g = 0; g < kg; ++g) {
            const float ws = scales[static_cast<size_t>(row / 64 * kg + g) * 64 + (row % 64)];
            for (int i = 0; i < 64; ++i) {
                const int k = g * 64 + i;
                const float wv = hcn_e4m3_to_float(codes[hcn_code_index(row, k, kg)]) * ws;
                acc += xq[k] * wv;
            }
        }
        const float a = __bfloat162float(__float2bfloat16_rn(acc));
        const float sig = __fdividef(1.0f, 1.0f + __expf(-a));
        const float sg = __bfloat162float(__float2bfloat16_rn(sig));
        const float nv = __bfloat162float(normed[(static_cast<size_t>(r) * 4 + s) * D + d]);
        part[s] = __bfloat162float(__float2bfloat16_rn(sg * nv));
    }
    const float tot = ((part[0] + part[1]) + part[2]) + part[3];
    mixed[static_cast<size_t>(r) * D + d] =
        __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(tot * 0.25f)));
}

void launch_candidate(const __nv_bfloat16* act, const uint4* w, const float2* ws,
                      const __nv_bfloat16* normed, __nv_bfloat16* mixed,
                      int M, int D, cudaStream_t stream) {
    if (M <= 0 || D <= 0) return;
    const dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>((D + 255) / 256));
    hcn_upmix_baseline_kernel<<<grid, 256, 0, stream>>>(
        act, reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const float*>(ws),
        normed, mixed, M, D);
}
'''

# Save as kernelforge/cuda/hcn_upmix/cases.cuh (inside namespace kf_harness).
CASES_CUH = r'''
static uint32_t hcn_f32_bits(float v) {
    uint32_t b;
    std::memcpy(&b, &v, 4);
    return b;
}

static uint8_t hcn_f32_to_e4m3_host(float val) {
    const uint32_t bits = hcn_f32_bits(val);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const float a = std::fabs(val);
    if (a >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (a < 0.0009765625f) return sign;
    if (a < 0.015625f) {
        const uint32_t m = static_cast<uint32_t>(std::nearbyint(a * 512.0f));
        return static_cast<uint8_t>(sign | std::min<uint32_t>(m, 8u));
    }
    const uint32_t abits = bits & 0x7FFFFFFFu;
    const int exp_f32 = static_cast<int>(abits >> 23) - 127;
    const uint32_t mant = abits & 0x7FFFFFu;
    const uint32_t lsb = (mant >> 20) & 1u;
    const uint32_t round_inc =
        (((mant & 0xFFFFFu) > 0x80000u) || (((mant & 0xFFFFFu) == 0x80000u) && lsb == 1u)) ? 1u : 0u;
    const uint32_t rounded = (static_cast<uint32_t>(exp_f32 + 7) << 3) | (mant >> 20);
    return static_cast<uint8_t>(sign | std::min<uint32_t>(rounded + round_inc, 0x7Eu));
}

static float hcn_e4m3_to_float_host(uint8_t c) {
    const int s = (c >> 7) & 1;
    const int e = (c >> 3) & 0xF;
    const int m = c & 7;
    float v;
    if (e == 0) v = std::ldexp(static_cast<float>(m), -9);
    else if (e == 15 && m == 7) v = std::nanf("");
    else v = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
    return s ? -v : v;
}

static size_t hcn_code_index_host(int row, int k, int kg) {
    const int t = row / 64;
    const int a = (row % 64) / 8;
    const int rlow = row % 8;
    const int g = k / 64;
    const int kin = k % 64;
    const int h = kin / 32;
    const int q = kin % 32;
    const int bhi = q / 16;
    const int low = q % 16;
    const int blo = (low < 8) ? (low & 1) : (2 + ((low - 8) & 1));
    const int t4 = (low < 8) ? (low >> 1) : ((low - 8) >> 1);
    const int b = 4 * bhi + blo;
    const int lane = 4 * rlow + t4;
    return (((((static_cast<size_t>(t) * kg + g) * 8 + a) * 32 + lane) * 2 + h) * 8 + b);
}

static void hcn_upmix_case(Bench &b, int M, int D, bool skew, bool timed = false) {
    using bf = __nv_bfloat16;
    constexpr int K = 256;
    const int n = 4 * D;
    const int kg = K / 64;
    const int npad = (n + 127) / 128 * 128;
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
    std::vector<bf> act(static_cast<size_t>(M) * K), normed(static_cast<size_t>(M) * 4 * D);
    for (auto &v : act) v = __float2bfloat16(dist(b.rng));
    for (auto &v : normed) v = __float2bfloat16(dist(b.rng));
    std::vector<uint8_t> raw(static_cast<size_t>(n) * K);
    std::vector<float> scales(static_cast<size_t>(npad) * kg, 1.0f);
    for (int row = 0; row < n; ++row) {
        for (int g = 0; g < kg; ++g) {
            float vals[64];
            float amax = 0.0f;
            for (int i = 0; i < 64; ++i) {
                const float v = __bfloat162float(__float2bfloat16_rn(dist(b.rng)));
                vals[i] = v;
                amax = std::max(amax, std::fabs(v));
            }
            const float sc = amax > 0.0f ? amax / 448.0f : 1.0f;
            const float inv = amax > 0.0f ? 448.0f / amax : 0.0f;
            scales[static_cast<size_t>((row / 64) * kg + g) * 64 + (row % 64)] = sc;
            for (int i = 0; i < 64; ++i)
                raw[static_cast<size_t>(row) * K + g * 64 + i] = hcn_f32_to_e4m3_host(vals[i] * inv);
        }
    }
    std::vector<uint8_t> codes(static_cast<size_t>(npad) * K, 0);
    for (int row = 0; row < n; ++row)
        for (int col = 0; col < K; ++col)
            codes[hcn_code_index_host(row, col, kg)] = raw[static_cast<size_t>(row) * K + col];

    // CPU reference (float, scalar order).
    std::vector<bf> expected(static_cast<size_t>(M) * D);
    for (int r = 0; r < M; ++r) {
        float xq[K];
        for (int g = 0; g < kg; ++g) {
            float amax = 0.0f;
            for (int i = 0; i < 64; ++i) {
                const float v = __bfloat162float(act[static_cast<size_t>(r) * K + g * 64 + i]);
                amax = std::max(amax, std::fabs(v));
            }
            const float inv = amax > 0.0f ? 448.0f / amax : 0.0f;
            const float xsc = amax * (1.0f / 448.0f);
            for (int i = 0; i < 64; ++i) {
                const float v = __bfloat162float(act[static_cast<size_t>(r) * K + g * 64 + i]);
                xq[g * 64 + i] = hcn_e4m3_to_float_host(hcn_f32_to_e4m3_host(v * inv)) * xsc;
            }
        }
        for (int d = 0; d < D; ++d) {
            float part[4];
            for (int s = 0; s < 4; ++s) {
                const int row = s * D + d;
                float acc = 0.0f;
                for (int g = 0; g < kg; ++g) {
                    const float ws = scales[static_cast<size_t>((row / 64) * kg + g) * 64 + (row % 64)];
                    for (int i = 0; i < 64; ++i) {
                        const int k = g * 64 + i;
                        const float wv = hcn_e4m3_to_float_host(codes[hcn_code_index_host(row, k, kg)]) * ws;
                        acc += xq[k] * wv;
                    }
                }
                const float a = __bfloat162float(__float2bfloat16_rn(acc));
                const float sig = 1.0f / (1.0f + std::exp(-a));
                const float sg = __bfloat162float(__float2bfloat16_rn(sig));
                const float nv = __bfloat162float(normed[(static_cast<size_t>(r) * 4 + s) * D + d]);
                part[s] = __bfloat162float(__float2bfloat16_rn(sg * nv));
            }
            const float tot = ((part[0] + part[1]) + part[2]) + part[3];
            expected[static_cast<size_t>(r) * D + d] = __float2bfloat16_rn(tot * 0.25f);
        }
    }

    std::vector<uint4> wvec(codes.size() / sizeof(uint4));
    std::memcpy(wvec.data(), codes.data(), codes.size());
    std::vector<float2> wsvec(scales.size() / 2);
    std::memcpy(wsvec.data(), scales.data(), scales.size() * sizeof(float));

    Buffer<bf> A("act", act, skew), N("normed", normed, skew);
    Buffer<uint4> W("w_codes", wvec, skew);
    Buffer<float2> WS("w_scales", wsvec, skew);
    Buffer<bf> O("mixed", static_cast<size_t>(M) * D, Allocation::OUTPUT, skew);
    const size_t bytes = codes.size() + scales.size() * 4 +
                         static_cast<size_t>(M) * (2 * K + 2 * 4 * D + 2 * D);
    b.exercise({M, D, K}, bytes, timed, {&A, &W, &WS, &N, &O},
        [&](auto fn) { fn(A.ptr(), W.ptr(), WS.ptr(), N.ptr(), O.ptr(), M, D, b.stream); },
        [&]() {
            const auto got = O.read();
            double worst = 0.0;
            int bad = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                const double g = __bfloat162float(got[i]);
                const double r = __bfloat162float(expected[i]);
                const double err = std::abs(g - r);
                if (!std::isfinite(err) || err > 2e-2 + 2e-2 * std::abs(r)) ++bad;
                worst = std::max(worst, err);
            }
            require(bad == 0, "hcn upmix mismatches=" + std::to_string(bad) +
                                  " max=" + std::to_string(worst));
            b.max_error = std::max(b.max_error, worst);
        });
}

static void run_cases(Bench &b) {
    hcn_upmix_case(b, 1, 2048, false);
    if (b.quick) return;
    hcn_upmix_case(b, 5, 2048, true);
    hcn_upmix_case(b, 7, 2048, false);
    hcn_upmix_case(b, 16, 2048, false);
    hcn_upmix_case(b, 17, 2048, false);
    hcn_upmix_case(b, 32, 2048, false);
    hcn_upmix_case(b, 33, 2048, false);
    hcn_upmix_case(b, 64, 2048, false);
    hcn_upmix_case(b, 1, 2048, false, true);
}
'''

# In kernelforge/holdout.py:
# _EXTRA["hcn_upmix"] = (
#     "hcn_upmix_case(b, 3, 2048, true);",
#     "hcn_upmix_case(b, 9, 2048, false);",
#     "hcn_upmix_case(b, 33 + int(b.seed % 31), 2048, true);",
# )
