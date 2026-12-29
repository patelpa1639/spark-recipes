// Correctness stub for the standalone harness. This is a CUDA-core scalar
// implementation, not an optimized candidate. Replace it with a real kernel
// using the same launch_candidate signature.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstddef>

using bf16 = __nv_bfloat16;

__device__ __forceinline__ float e4m3_to_float_dev(uint8_t c) {
    const int s = (c >> 7) & 1;
    const int e = (c >> 3) & 0xF;
    const int m = c & 7;
    float v;
    if (e == 0) v = ldexpf(static_cast<float>(m), -9);
    else if (e == 15 && m == 7) v = __int_as_float(0x7fc00000);
    else v = ldexpf(1.0f + static_cast<float>(m) / 8.0f, e - 7);
    return s ? -v : v;
}

__device__ __forceinline__ uint8_t f32_to_e4m3_dev(float val) {
    const uint32_t bits = __float_as_uint(val);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const float a = fabsf(val);
    if (a >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (a < 0.0009765625f) return sign;
    if (a < 0.015625f) {
        const uint32_t m = static_cast<uint32_t>(rintf(a * 512.0f));
        return static_cast<uint8_t>(sign | (m > 8u ? 8u : m));
    }
    const uint32_t abits = bits & 0x7FFFFFFFu;
    const int exp_f32 = static_cast<int>(abits >> 23) - 127;
    const uint32_t mant = abits & 0x7FFFFFu;
    const uint32_t lsb = (mant >> 20) & 1u;
    const uint32_t round_inc =
        (((mant & 0xFFFFFu) > 0x80000u) || (((mant & 0xFFFFFu) == 0x80000u) && lsb == 1u)) ? 1u : 0u;
    const uint32_t rounded = (static_cast<uint32_t>(exp_f32 + 7) << 3) | (mant >> 20);
    const uint32_t out = rounded + round_inc;
    return static_cast<uint8_t>(sign | (out > 0x7Eu ? 0x7Eu : out));
}

__device__ __forceinline__ size_t code_index_dev(int row, int k, int kg) {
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

__global__ void cand_upmix_kernel(const bf16* __restrict__ act,
                                  const uint8_t* __restrict__ codes,
                                  const float* __restrict__ scales,
                                  const bf16* __restrict__ normed,
                                  bf16* __restrict__ mixed,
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
            xq[g * 64 + i] = e4m3_to_float_dev(f32_to_e4m3_dev(v * inv)) * xsc;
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
                const float wv = e4m3_to_float_dev(codes[code_index_dev(row, k, kg)]) * ws;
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

void launch_candidate(const bf16* act, const uint4* w, const float2* ws,
                      const bf16* normed, bf16* mixed, int M, int D, cudaStream_t stream) {
    if (M <= 0 || D <= 0) return;
    const dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>((D + 255) / 256));
    cand_upmix_kernel<<<grid, 256, 0, stream>>>(
        act, reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const float*>(ws),
        normed, mixed, M, D);
}
