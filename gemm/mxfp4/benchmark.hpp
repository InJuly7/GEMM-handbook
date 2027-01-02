// Shared standalone transform_b benchmark. Humming 2c3631b, Apache-2.0, modified.
#pragma once

#include <cuda_fp8.h>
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

constexpr int N = 8192, K = 8192;
constexpr int elems = 32;  // FP4 weights decoded by one thread
constexpr int fragments = N * K / elems;
constexpr int threads = 256;

template <class Launch>
int benchmark(int argc, char **argv, Launch run) {
    if (argc != 2 || (strcmp(argv[1], "unit") && strcmp(argv[1], "mixed"))) {
        fprintf(stderr, "expected unit or mixed\n");
        return 2;
    }
    const bool mixed = !strcmp(argv[1], "mixed");
    // Generate real E2M1 values first, then independently pack the input and reference.
    constexpr float mags[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    unsigned char lut[13][16] = {};
    for (int e = 1; e <= 12; ++e)
        for (int c = 0; c < 16; ++c) {
            const float x = std::ldexp(mags[c & 7], e - 6);
            lut[e][c] = __nv_cvt_float_to_fp8(c & 8 ? -x : x, __NV_SATFINITE, __NV_E4M3);
        }
    std::vector<uint4> q(fragments), reference(2 * fragments);
    std::vector<unsigned> scales(fragments);
    unsigned seed = 1729;
    auto random_word = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    for (int t = 0; t < fragments; ++t) {
        unsigned words[elems / 8] = {};
        for (int i = 0; i < elems / 8; ++i) {
            const unsigned e = mixed ? 1 + random_word() % 12 : 1;
            scales[t] |= e << (8 * i);
            auto *dst = reinterpret_cast<unsigned char *>(&reference[t + (i / 2) * fragments]);
            const unsigned bits = random_word();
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
    constexpr size_t bytes = fragments * sizeof(uint4);
    uint4 *input;
    CUDA(cudaMalloc(&input, bytes));
    unsigned *s;
    CUDA(cudaMalloc(&s, bytes / 4));
    uint4 *out;
    CUDA(cudaMalloc(&out, 2 * bytes));
    CUDA(cudaMemcpy(input, q.data(), bytes, cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(s, scales.data(), bytes / 4, cudaMemcpyHostToDevice));
    CUDA(cudaMemset(out, 255, 2 * bytes));
    auto launch = [&]() {
        run(input, s, out);
        CUDA(cudaGetLastError());
    };
    std::vector<uint4> result(2 * fragments);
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
    return 0;
}
