// Humming 2c3631b, datatype/dequant_fused.cuh (Apache-2.0). Modified for isolated measurements.
// scalar | parent: none | strategy: baseline
// CUDA 12.8: nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a scalar.cu -o scalar && ./scalar mixed
#include <cuda_fp8.h>

// Four packed words, each with its own group exponent e in [1,12].
// Signs for the low and high halves occupy bits 3 and 7 of each byte.
__device__ __forceinline__ void decode(const unsigned *q, unsigned *r, unsigned s) {
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned e = (s >> (8 * i)) & 255u;
        const unsigned w = q[i];

#pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            unsigned packed = 0;
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned m = (w >> (16 * h + 4 * j)) & 7u;

                // E2M1 subnormals use exponent zero. Apply the internal factor 2^(e-6).
                const float mag = m < 2 ? 0.5f * m : __uint_as_float(((m >> 1) + 126u) << 23 | ((m & 1u) << 22));
                const float scale = __uint_as_float((121u + e) << 23);
                const unsigned byte = __nv_cvt_float_to_fp8(mag * scale, __NV_SATFINITE, __NV_E4M3);

                packed |= byte << (8 * j);
            }
            r[2 * i + h] = packed | (((h == 0) ? w << 4 : w) & 0x80808080u);
        }
    }
    // WGMMA RS order within each four-register fragment.
#pragma unroll
    for (unsigned i = 0; i < 8; i += 4) {
        const unsigned t = r[i + 1];
        r[i + 1] = r[i + 2];
        r[i + 2] = t;
    }
}

#ifndef HUMMING_EMBED
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

#define CUDA(expr)                                                       \
    do {                                                                 \
        cudaError_t err = (expr);                                        \
        if (err != cudaSuccess) {                                        \
            fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(err)); \
            exit(1);                                                     \
        }                                                                \
    } while (0)

constexpr int fragments = 8192 * 8192 / 32;
constexpr int threads = 256;

__global__ void transform_b(const uint4 *q, const unsigned *scales, uint4 *out) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    uint4 x = q[t];
    unsigned in[] = {x.x, x.y, x.z, x.w}, r[8];
    decode(in, r, scales[t]);
    out[t] = make_uint4(r[0], r[1], r[2], r[3]);
    out[t + fragments] = make_uint4(r[4], r[5], r[6], r[7]);
}

int main(int argc, char **argv) {
    if (argc != 2 || (strcmp(argv[1], "unit") && strcmp(argv[1], "mixed"))) {
        fprintf(stderr, "expected unit or mixed\n");
        return 2;
    }
    bool mixed = !strcmp(argv[1], "mixed");
    std::vector<uint4> q(fragments), reference(2 * fragments), result(2 * fragments);
    std::vector<unsigned> scales(fragments);
    unsigned seed = 1729;
    auto random_word = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    // Generate real E2M1 values first, then independently pack the input and reference.
    constexpr float mags[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    unsigned char lut[13][16] = {};
    for (int e = 1; e <= 12; ++e)
        for (int c = 0; c < 16; ++c) {
            float x = std::ldexp(mags[c & 7], e - 6);
            lut[e][c] = __nv_cvt_float_to_fp8(c & 8 ? -x : x, __NV_SATFINITE, __NV_E4M3);
        }
    for (int t = 0; t < fragments; ++t) {
        unsigned words[4] = {};
        for (int i = 0; i < 4; ++i) {
            unsigned e = mixed ? 1 + random_word() % 12 : 1;
            scales[t] |= e << (8 * i);
            auto *dst = reinterpret_cast<unsigned char *>(&reference[t + (i / 2) * fragments]);
            unsigned bits = random_word();
            for (int j = 0; j < 8; ++j) {
                unsigned c = (bits >> (4 * j)) & 15;
                if (!mixed) c = (c & 8) | 2;
                if (c == 8) c = 0;
                words[i] |= ((c & 7) << (4 * j)) | ((c & 8) << (8 * (j % 4) + 4 * (j / 4)));
                dst[8 * (j / 4) + 4 * (i % 2) + j % 4] = lut[e][c];
            }
        }
        q[t] = make_uint4(words[0], words[1], words[2], words[3]);
    }
    uint4 *input, *out;
    unsigned *s;
    constexpr size_t bytes = fragments * sizeof(uint4);
    CUDA(cudaMalloc(&input, bytes));
    CUDA(cudaMalloc(&s, bytes / 4));
    CUDA(cudaMalloc(&out, 2 * bytes));
    CUDA(cudaMemcpy(input, q.data(), bytes, cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(s, scales.data(), bytes / 4, cudaMemcpyHostToDevice));
    CUDA(cudaMemset(out, 255, 2 * bytes));
    auto launch = [&]() {
        transform_b<<<fragments / threads, threads>>>(input, s, out);
        CUDA(cudaGetLastError());
    };
    auto check = [&]() {
        CUDA(cudaMemcpy(result.data(), out, 2 * bytes, cudaMemcpyDeviceToHost));
        if (memcmp(result.data(), reference.data(), 2 * bytes)) {
            fprintf(stderr, "byte mismatch\n");
            exit(1);
        }
    };
    launch();
    check();
    for (int i = 0; i < 4; ++i) launch();
    cudaEvent_t events[8];
    for (auto &ev : events) CUDA(cudaEventCreate(&ev));
    for (int i = 0; i < 7; ++i) {
        CUDA(cudaEventRecord(events[i]));
        for (int j = 0; j < 3; ++j) launch();
    }
    CUDA(cudaEventRecord(events[7]));
    CUDA(cudaEventSynchronize(events[7]));
    check();
    printf("{\"exact\":true,\"us\":[");
    for (int i = 0; i < 7; ++i) {
        float ms;
        CUDA(cudaEventElapsedTime(&ms, events[i], events[i + 1]));
        printf("%s%.6f", i ? "," : "", ms * 1000 / 3);
    }
    puts("]}");
    for (auto ev : events) CUDA(cudaEventDestroy(ev));
    CUDA(cudaFree(input));
    CUDA(cudaFree(s));
    CUDA(cudaFree(out));
}
#endif
