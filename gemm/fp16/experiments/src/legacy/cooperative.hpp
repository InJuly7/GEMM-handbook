// SPDX-License-Identifier: GPL-3.0-only
#pragma once

// Legacy cooperative launch and its original timing and validation protocol.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

constexpr int M = 4096, N = 8192, K = 8192;

void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA line %d: %s\n", line, cudaGetErrorString(status));
        exit(1);
    }
}
#define CHECK(op) check((op), __LINE__)
void blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS status %d\n", int(status));
        exit(1);
    }
}

// FP16 B[K,N] -> W[K/8,N,8] and unit scale[N], M=4096, N=K=8192.
// One element/thread. pack<<<K*N/256,256>>>(b,w,scale);
__global__ void pack(const half* b, half* w, half* scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = i / N, n = i % N;
    w[(k / 8 * N + n) * 8 + k % 8] = b[i];
    if (i < N) scale[i] = __float2half(1.f);
}
// FP16 A[M,K] or B[K,N], M=4096, N=K=8192. One element/thread.
// fill<<<size/256,256>>>(dst,size,seed,exact);
__global__ void fill(half* dst, int size, uint32_t seed, bool exact) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    uint32_t x = i ^ seed;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    x ^= x >> 16;
    float value = exact ? ((x & 1) ? 1.f : -1.f) * (1 + ((x >> 1) & 1)) : float(x >> 8) * 0x1p-24f - 0.5f;
    dst[i] = __float2half(value);
}

void init_inputs(half* a, half* b, bool exact) {
    fill<<<M * K / 256, 256>>>(a, M * K, 0x12345678u, exact);
    CHECK(cudaGetLastError());
    fill<<<K * N / 256, 256>>>(b, K * N, 0x9abcdef0u, exact);
    CHECK(cudaGetLastError());
}

template <int Blocks, int LockCount, class Kernel, class Launch>
int benchmark(int argc, char **argv, Kernel kernel, Launch run) {
    cudaDeviceProp info{};
    CHECK(cudaGetDeviceProperties(&info, 0));
    int active = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, 256, 0));
    printf("%s SM=%d resident=%d CTAs/SM\n", info.name, info.multiProcessorCount, active);
    // 归约有跨 CTA 依赖。所有版本都用同样的协作启动，保证全部 CTA 可同时驻留。
    if (!info.cooperativeLaunch || info.major != 9 || active * info.multiProcessorCount < Blocks) return 2;
    half *a, *b, *w, *c, *scale;
    float* ref;
    int* locks;
    CHECK(cudaMalloc(&a, M * K * sizeof(half)));
    CHECK(cudaMalloc(&b, K * N * sizeof(half)));
    CHECK(cudaMalloc(&w, K * N * sizeof(half)));
    CHECK(cudaMalloc(&c, M * N * sizeof(half)));
    CHECK(cudaMalloc(&ref, M * N * sizeof(float)));
    CHECK(cudaMalloc(&scale, N * sizeof(half)));
    CHECK(cudaMalloc(&locks, LockCount * sizeof(int)));
    CHECK(cudaMemset(locks, 0, LockCount * sizeof(int)));
    auto launch = [&]() {
        run(a, w, c, scale, locks);
        CHECK(cudaGetLastError());
    };
    if (argc == 2 && !strcmp(argv[1], "--profile")) {
        init_inputs(a, b, false);
        pack<<<K * N / 256, 256>>>(b, w, scale);
        CHECK(cudaGetLastError());
        for (int i = 0; i < 6; ++i) launch();
        CHECK(cudaDeviceSynchronize());
        for (half *ptr : {a, b, w, c, scale}) CHECK(cudaFree(ptr));
        CHECK(cudaFree(locks));
        CHECK(cudaFree(ref));
        return 0;
    }
    cublasHandle_t handle;
    blas(cublasCreate(&handle));
    float alpha = 1, beta = 0;
    std::vector<half> out(M * N);
    std::vector<float> gold(M * N);
    for (bool exact : {true, false}) {
        init_inputs(a, b, exact);
        pack<<<K * N / 256, 256>>>(b, w, scale);
        CHECK(cudaGetLastError());
        // cuBLAS 使用列主序，以原始 B 计算 C^T = B^T A^T。
        blas(cublasGemmEx(handle,
                          CUBLAS_OP_N,
                          CUBLAS_OP_N,
                          N,
                          M,
                          K,
                          &alpha,
                          b,
                          CUDA_R_16F,
                          N,
                          a,
                          CUDA_R_16F,
                          K,
                          &beta,
                          ref,
                          CUDA_R_32F,
                          N,
                          CUBLAS_COMPUTE_32F,
                          CUBLAS_GEMM_DEFAULT));
        CHECK(cudaMemcpy(gold.data(), ref, M * N * sizeof(float), cudaMemcpyDeviceToHost));
        auto validate = [&]() {
            CHECK(cudaMemcpy(out.data(), c, M * N * sizeof(half), cudaMemcpyDeviceToHost));
            int state[LockCount];
            CHECK(cudaMemcpy(state, locks, sizeof(state), cudaMemcpyDeviceToHost));
            for (int v : state)
                if (v != 0) {
                    fprintf(stderr, "unfinished reduction %d\n", v);
                    exit(3);
                }
            double err = 0, norm = 0, worst = 0;
            for (int i = 0; i < M * N; ++i) {
                double v = gold[i], diff = __half2float(out[i]) - v;
                if (!std::isfinite(diff)) {
                    fprintf(stderr, "nonfinite C[%d]\n", i);
                    exit(4);
                }
                err += diff * diff;
                norm += v * v;
                worst = std::max(worst, std::abs(diff));
            }
            double rel = std::sqrt(err / norm);
            printf("%s count=%d max_abs=%.8g rel_L2=%.8g\n", exact ? "integer" : "uniform", M * N, worst, rel);
            if (!(rel <= (exact ? 0.0 : 0.02))) exit(5);
        };
        CHECK(cudaMemset(c, 0xff, M * N * sizeof(half)));
        launch();
        validate();
        constexpr int runs = 7, batch = 3;
        cudaEvent_t events[runs + 1];
        for (auto& e : events) CHECK(cudaEventCreate(&e));
        for (int i = 0; i < 5; ++i) launch();
        CHECK(cudaEventRecord(events[0]));
        for (int i = 0; i < runs; ++i) {
            for (int j = 0; j < batch; ++j) launch();
            CHECK(cudaEventRecord(events[i + 1]));
        }
        CHECK(cudaEventSynchronize(events[runs]));
        validate();
        printf("%s samples_us", exact ? "integer" : "uniform");
        float us[runs];
        for (int i = 0; i < runs; ++i) {
            CHECK(cudaEventElapsedTime(&us[i], events[i], events[i + 1]));
            us[i] *= 1000.f / batch;
            printf(" %.4f", us[i]);
        }
        std::sort(us, us + runs);
        printf("\nmedian_ms=%.6f TFLOP/s=%.3f PASS\n", us[3] / 1000, 2.0 * M * N * K / (us[3] * 1e6));
        for (auto e : events) CHECK(cudaEventDestroy(e));
    }
    blas(cublasDestroy(handle));
    CHECK(cudaFree(locks));
    CHECK(cudaFree(ref));
    CHECK(cudaFree(scale));
    CHECK(cudaFree(c));
    CHECK(cudaFree(w));
    CHECK(cudaFree(b));
    CHECK(cudaFree(a));
    return 0;
}
