// Standalone starter harness for TensorFold FlashNext fn_hcn_upmix_norm_fp8g.
// Read-only against TensorFold: compile with
//   nvcc -std=c++17 -O3 -arch=sm_121 \
//     -I$HOME/ai/Qwen4-35B-FP8-DGX-Spark/TensorFold/zig/kernels/cuda \
//     hcn_upmix_harness.cu hcn_upmix_candidate.cu -o hcn_upmix_harness
// Do not run on Spark 1 while the model server owns the GPU. This file never
// modifies TensorFold and makes no speedup claim.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "flashnext_hcn.cuh"

using bf16 = __nv_bfloat16;

static constexpr int K = 256;
static constexpr int SS = 4;
static constexpr int KG = 4;
static constexpr int GROUP = 64;

// Implemented in hcn_upmix_candidate.cu (replace that file with a candidate).
void launch_candidate(const bf16* act, const uint4* w, const float2* ws,
                      const bf16* normed, bf16* mixed, int M, int D, cudaStream_t stream);

// Exact TensorFold body as the reference. Dispatch matches GB10 (48 SMs,
// hcn_upmix_dtile=16) in cuda_batch_hc.zig: MT=1 for M<=16, 2 for M<=32,
// 4 for the remaining M<128 decode/prompt-ish rows.
template <int MT, int NT>
__global__ void __launch_bounds__(128) ref_upmix_norm_fp8g_kernel(
        const bf16* __restrict__ act, const void* __restrict__ w,
        const float2* __restrict__ ws, const bf16* __restrict__ normed,
        bf16* __restrict__ mixed, int M, int D) {
    hcn::upmix_norm_decode_body<true, MT, NT>(act, w, ws, normed, mixed, M, D);
}

static void launch_tf_reference(const bf16* act, const uint4* w, const float2* ws,
                                const bf16* normed, bf16* mixed, int M, int D,
                                cudaStream_t stream) {
    if (D <= 0 || D % 16 != 0 || M <= 0) throw std::runtime_error("bad shape for TF reference");
    int bm;
    int grid;
    if (M <= 16) {
        bm = 16;
        grid = ((M + bm - 1) / bm) * (D / 16);
        ref_upmix_norm_fp8g_kernel<1, 2><<<grid, 128, 0, stream>>>(act, w, ws, normed, mixed, M, D);
    } else if (M <= 32) {
        bm = 32;
        grid = ((M + bm - 1) / bm) * (D / 16);
        ref_upmix_norm_fp8g_kernel<2, 2><<<grid, 128, 0, stream>>>(act, w, ws, normed, mixed, M, D);
    } else {
        bm = 64;
        grid = ((M + bm - 1) / bm) * (D / 16);
        ref_upmix_norm_fp8g_kernel<4, 2><<<grid, 128, 0, stream>>>(act, w, ws, normed, mixed, M, D);
    }
}

// ---------------------------------------------------------------------------
// Host helpers: E4M3 conversion and TensorFold denseFp8g packing (see
// cuda_projection.zig denseFp8g and cuda/fp8.zig packCodes/packScales).

static uint32_t f32_bits(float v) {
    uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

static float bits_f32(uint32_t b) {
    float v;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

// Port of denseFp8g's f32ToE4M3 (round-to-nearest-even, satfinite 448).
static uint8_t f32_to_e4m3(float val) {
    const uint32_t bits = f32_bits(val);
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

static float e4m3_to_float(uint8_t c) {
    const int s = (c >> 7) & 1;
    const int e = (c >> 3) & 0xF;
    const int m = c & 7;
    float v;
    if (e == 0) {
        v = std::ldexp(static_cast<float>(m), -9);
    } else if (e == 15 && m == 7) {
        v = std::nanf("");
    } else {
        v = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
    }
    return s ? -v : v;
}

static float bf_round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// Inverse of fp8.packCodes' kin() placement for one (row, k) byte.
// Layout: [t=npad/64][g=k/64][a=8][lane=32][h=2][b=8].
static size_t code_index(int row, int k, int kg) {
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

struct PackedWeight {
    int n = 0;
    int k = 0;
    int npad = 0;
    std::vector<uint8_t> codes;
    std::vector<float> scales;
};

static PackedWeight make_weight(int D, std::mt19937& rng) {
    PackedWeight out;
    out.n = SS * D;
    out.k = K;
    const int kg = out.k / GROUP;
    out.npad = (out.n + 127) / 128 * 128;
    out.codes.assign(static_cast<size_t>(out.npad) * out.k, 0);
    out.scales.assign(static_cast<size_t>(out.npad) * kg, 1.0f);
    std::normal_distribution<float> dist(0.0f, 0.05f);
    std::vector<uint8_t> raw(static_cast<size_t>(out.n) * out.k);
    for (int row = 0; row < out.n; ++row) {
        const int tile = row / 64;
        const int c = row % 64;
        for (int g = 0; g < kg; ++g) {
            float vals[GROUP];
            float amax = 0.0f;
            for (int i = 0; i < GROUP; ++i) {
                const float v = bf_round(dist(rng));
                vals[i] = v;
                amax = std::max(amax, std::fabs(v));
            }
            const float sc = (amax > 0.0f) ? amax / 448.0f : 1.0f;
            const float inv = (amax > 0.0f) ? 448.0f / amax : 0.0f;
            out.scales[static_cast<size_t>(tile * kg + g) * 64 + c] = sc;
            for (int i = 0; i < GROUP; ++i) {
                raw[static_cast<size_t>(row) * out.k + g * GROUP + i] = f32_to_e4m3(vals[i] * inv);
            }
        }
    }
    for (int row = 0; row < out.n; ++row) {
        for (int col = 0; col < out.k; ++col) {
            out.codes[code_index(row, col, kg)] = raw[static_cast<size_t>(row) * out.k + col];
        }
    }
    return out;
}

static std::vector<bf16> make_bf16(size_t count, std::mt19937& rng, float scale = 1.0f) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<bf16> v(count);
    for (auto& x : v) x = __float2bfloat16_rn(dist(rng));
    return v;
}

// Independent CPU reference. Approximates TF's fast sigmoid with expf and
// accumulates in FP32 in scalar order; use the TF reference for bit checks.
static std::vector<bf16> cpu_reference(const std::vector<bf16>& act,
                                       const PackedWeight& w,
                                       const std::vector<bf16>& normed,
                                       int M, int D) {
    const int kg = K / GROUP;
    std::vector<bf16> out(static_cast<size_t>(M) * D);
    for (int r = 0; r < M; ++r) {
        float xq[K];
        for (int g = 0; g < kg; ++g) {
            float amax = 0.0f;
            for (int i = 0; i < GROUP; ++i) {
                const float v = __bfloat162float(act[static_cast<size_t>(r) * K + g * GROUP + i]);
                amax = std::max(amax, std::fabs(v));
            }
            const float inv = (amax > 0.0f) ? 448.0f / amax : 0.0f;
            const float xsc = amax * (1.0f / 448.0f);
            for (int i = 0; i < GROUP; ++i) {
                const float v = __bfloat162float(act[static_cast<size_t>(r) * K + g * GROUP + i]);
                xq[g * GROUP + i] = e4m3_to_float(f32_to_e4m3(v * inv)) * xsc;
            }
        }
        for (int d = 0; d < D; ++d) {
            float part[SS];
            for (int s = 0; s < SS; ++s) {
                const int row = s * D + d;
                float acc = 0.0f;
                for (int g = 0; g < kg; ++g) {
                    const float ws = w.scales[static_cast<size_t>(row / 64 * kg + g) * 64 + (row % 64)];
                    for (int i = 0; i < GROUP; ++i) {
                        const int k = g * GROUP + i;
                        const float wv = e4m3_to_float(w.codes[code_index(row, k, kg)]) * ws;
                        acc += xq[k] * wv;
                    }
                }
                const float a = bf_round(acc);
                const float sig = 1.0f / (1.0f + std::exp(-a));
                const float sg = bf_round(sig);
                const float nv = __bfloat162float(normed[(static_cast<size_t>(r) * SS + s) * D + d]);
                part[s] = bf_round(sg * nv);
            }
            const float tot = ((part[0] + part[1]) + part[2]) + part[3];
            out[static_cast<size_t>(r) * D + d] = __float2bfloat16_rn(bf_round(tot * 0.25f));
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Device buffer + comparison + timing.

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n) : count(n) {
        if (cudaMalloc(reinterpret_cast<void**>(&ptr), std::max<size_t>(1, n) * sizeof(T)) != cudaSuccess)
            throw std::runtime_error("cudaMalloc failed");
    }
    ~DevBuf() { if (ptr) cudaFree(ptr); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const std::vector<T>& v) {
        if (v.size() != count) throw std::runtime_error("upload size mismatch");
        if (cudaMemcpy(ptr, v.data(), count * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("cudaMemcpy H2D failed");
    }
    std::vector<T> download() const {
        std::vector<T> v(count);
        if (cudaMemcpy(v.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess)
            throw std::runtime_error("cudaMemcpy D2H failed");
        return v;
    }
};

struct Diff {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double exact_pct = 0.0;
    bool bit_exact = false;
};

static Diff compare_bf16(const std::vector<bf16>& got, const std::vector<bf16>& ref) {
    if (got.size() != ref.size()) throw std::runtime_error("compare size mismatch");
    Diff d;
    size_t exact = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        uint16_t gb = 0, rb = 0;
        std::memcpy(&gb, &got[i], 2);
        std::memcpy(&rb, &ref[i], 2);
        if (gb == rb) ++exact;
        const double g = __bfloat162float(got[i]);
        const double r = __bfloat162float(ref[i]);
        const double err = std::fabs(g - r);
        d.max_abs = std::max(d.max_abs, err);
        d.max_rel = std::max(d.max_rel, err / std::max(1e-6, std::fabs(r)));
    }
    d.exact_pct = 100.0 * static_cast<double>(exact) / static_cast<double>(got.size());
    d.bit_exact = (exact == got.size());
    return d;
}

static bool within(const std::vector<bf16>& got, const std::vector<bf16>& ref, double abs_tol, double rel_tol) {
    if (got.size() != ref.size()) return false;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = __bfloat162float(got[i]);
        const double r = __bfloat162float(ref[i]);
        if (!std::isfinite(g) || std::fabs(g - r) > abs_tol + rel_tol * std::fabs(r)) return false;
    }
    return true;
}

__global__ void flush_l2_kernel(uint32_t* buf, size_t count, uint32_t val) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        buf[i] = static_cast<uint32_t>(i) * 2654435761u + val;
    }
}

struct CaseResult {
    int M = 0;
    int D = 0;
    Diff cand_vs_tf;
    Diff cpu_vs_tf;
    Diff cand_vs_cpu;
    double median_us = 0.0;
    double achieved_gbps = 0.0;
};

static CaseResult run_case(int M, int D, bool timed, bool quick, uint32_t seed,
                           int iters, int flush_mib, const PackedWeight& weight) {
    std::mt19937 rng(seed ^ (static_cast<uint32_t>(M) * 0x9E3779B9u) ^ static_cast<uint32_t>(D));
    const auto act_v = make_bf16(static_cast<size_t>(M) * K, rng, 1.0f);
    const auto norm_v = make_bf16(static_cast<size_t>(M) * SS * D, rng, 0.5f);

    // Reinterpret packed bytes as uint4 and float2 buffers.
    std::vector<uint4> wvec(weight.codes.size() / sizeof(uint4));
    std::memcpy(wvec.data(), weight.codes.data(), wvec.size() * sizeof(uint4));
    std::vector<float2> wsvec(weight.scales.size() / 2);
    std::memcpy(wsvec.data(), weight.scales.data(), wsvec.size() * sizeof(float2));

    DevBuf<bf16> act(act_v.size()), normed(norm_v.size()), mixed(static_cast<size_t>(M) * D);
    DevBuf<bf16> tf_mixed(static_cast<size_t>(M) * D);
    DevBuf<uint4> w(wvec.size());
    DevBuf<float2> ws(wsvec.size());
    act.upload(act_v);
    normed.upload(norm_v);
    w.upload(wvec);
    ws.upload(wsvec);

    cudaStream_t stream;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
        throw std::runtime_error("cudaStreamCreate failed");

    // Exact TF reference.
    launch_tf_reference(act.ptr, w.ptr, ws.ptr, normed.ptr, tf_mixed.ptr, M, D, stream);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("TF reference launch failed");
    if (cudaStreamSynchronize(stream) != cudaSuccess) throw std::runtime_error("TF reference sync failed");
    const auto tf_v = tf_mixed.download();

    // CPU sanity reference.
    const auto cpu_v = cpu_reference(act_v, weight, norm_v, M, D);
    CaseResult res;
    res.M = M;
    res.D = D;
    res.cpu_vs_tf = compare_bf16(cpu_v, tf_v);
    if (!within(cpu_v, tf_v, 5e-2, 5e-2)) {
        throw std::runtime_error("CPU reference disagrees with TF reference (packing or math mismatch)");
    }

    // Candidate.
    if (cudaMemset(mixed.ptr, 0xFF, static_cast<size_t>(M) * D * sizeof(bf16)) != cudaSuccess)
        throw std::runtime_error("memset failed");
    launch_candidate(act.ptr, w.ptr, ws.ptr, normed.ptr, mixed.ptr, M, D, stream);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("candidate launch failed");
    if (cudaStreamSynchronize(stream) != cudaSuccess) throw std::runtime_error("candidate sync failed");
    const auto cand_v = mixed.download();
    res.cand_vs_tf = compare_bf16(cand_v, tf_v);
    res.cand_vs_cpu = compare_bf16(cand_v, cpu_v);
    if (!within(cand_v, tf_v, 2e-2, 2e-2)) {
        throw std::runtime_error("candidate outside tolerance against TF reference");
    }

    if (timed && !quick) {
        if (iters <= 0 || flush_mib <= 0) throw std::runtime_error("bad timing args");
        const size_t words = static_cast<size_t>(flush_mib) * 1024 * 1024 / sizeof(uint32_t);
        DevBuf<uint32_t> flush(words);
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        for (int i = 0; i < 5; ++i) {
            launch_candidate(act.ptr, w.ptr, ws.ptr, normed.ptr, mixed.ptr, M, D, stream);
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) throw std::runtime_error("warmup failed");
        std::vector<double> samples;
        samples.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            flush_l2_kernel<<<256, 256, 0, stream>>>(flush.ptr, words, seed + static_cast<uint32_t>(i));
            if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("flush failed");
            cudaEventRecord(start, stream);
            launch_candidate(act.ptr, w.ptr, ws.ptr, normed.ptr, mixed.ptr, M, D, stream);
            cudaEventRecord(stop, stream);
            cudaEventSynchronize(stop);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, start, stop);
            if (!(ms > 0.0f)) throw std::runtime_error("invalid event duration");
            samples.push_back(1000.0 * static_cast<double>(ms));
        }
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        std::sort(samples.begin(), samples.end());
        res.median_us = 0.5 * (samples[iters / 2] + samples[(iters - 1) / 2]);
        const double bytes = static_cast<double>(weight.codes.size()) +
                             static_cast<double>(weight.scales.size()) * 4.0 +
                             static_cast<double>(M) * (2.0 * K + 2.0 * SS * D + 2.0 * D);
        res.achieved_gbps = bytes / res.median_us / 1000.0;
    }
    cudaStreamDestroy(stream);
    return res;
}

int main_impl(int argc, char** argv) {
    const uint32_t seed = (argc > 1) ? static_cast<uint32_t>(std::stoul(argv[1])) : 1234u;
    const int iters = (argc > 2) ? std::stoi(argv[2]) : 50;
    const int flush_mib = (argc > 3) ? std::stoi(argv[3]) : 64;
    const bool quick = (argc > 4) ? (std::stoi(argv[4]) != 0) : false;

    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    printf("{\"device_sms\":%d,\"seed\":%u,\"iters\":%d,\"flush_mib\":%d,\"quick\":%s,",
           sms, seed, iters, flush_mib, quick ? "true" : "false");

    std::mt19937 wrng(seed ^ 0xA5A5A5A5u);
    const int D = 2048;
    const PackedWeight weight = make_weight(D, wrng);

    struct Shape { int M; int D; bool timed; };
    std::vector<Shape> shapes;
    if (quick) {
        shapes = {{1, D, false}};
    } else {
        shapes = {{1, D, true}, {7, D, false}, {16, D, false}, {17, D, false},
                  {32, D, false}, {33, D, false}, {64, D, false}};
    }
    printf("\"cases\":[");
    for (size_t i = 0; i < shapes.size(); ++i) {
        const auto r = run_case(shapes[i].M, shapes[i].D, shapes[i].timed, quick, seed,
                                iters, flush_mib, weight);
        printf("%s{\"M\":%d,\"D\":%d,\"tf_cpu_max_abs\":%.9g,\"cand_tf_max_abs\":%.9g,"
               "\"cand_tf_max_rel\":%.9g,\"cand_tf_exact_pct\":%.8f,\"cand_tf_bit_exact\":%s,"
               "\"cand_cpu_max_abs\":%.9g,\"median_us\":%.6f,\"achieved_gbps\":%.6f}",
               i ? "," : "", r.M, r.D, r.cpu_vs_tf.max_abs, r.cand_vs_tf.max_abs,
               r.cand_vs_tf.max_rel, r.cand_vs_tf.exact_pct, r.cand_vs_tf.bit_exact ? "true" : "false",
               r.cand_vs_cpu.max_abs, r.median_us, r.achieved_gbps);
    }
    printf("]}\n");
    return 0;
}

int main(int argc, char** argv) {
    try {
        return main_impl(argc, argv);
    } catch (const std::exception& e) {
        fprintf(stderr, "hcn_upmix_harness: %s\n", e.what());
        return 1;
    }
}
