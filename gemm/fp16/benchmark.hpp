// SPDX-License-Identifier: GPL-3.0-only
#pragma once

// Include once after the GEMM definition and its per-kernel configuration.
// One .cu is one executable. Only the launch and its error check are timed.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <vector>

#ifndef FP16_SEED_A
#define FP16_SEED_A 0x12345678u
#endif
#ifndef FP16_SEED_B
#define FP16_SEED_B 0x9abcdef0u
#endif

#ifdef FP16_EXTERNAL_REFERENCE
void reference_gemm(const half *a, const half *b, float *ref, int M, int N, int K);
#else
namespace {
void check(cublasStatus_t status, int line) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS line %d: status %d\n", line, int(status));
        exit(EXIT_FAILURE);
    }
}
#define CHECK(call) check((call), __LINE__)

}  // namespace

void reference_gemm(const half *a, const half *b, float *ref, int M, int N, int K) {
    cublasHandle_t handle;
    CHECK(cublasCreate(&handle));
    // cuBLAS column-major view: C^T = B^T A^T.
    const float alpha = 1, beta = 0;
    CHECK(cublasGemmEx(handle,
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
    CHECK(cublasDestroy(handle));
}

#undef CHECK
#endif

namespace {
constexpr int M = 4096, N = 8192, K = 8192;
#ifndef FP16_PACKED_ARGS
constexpr int Stripe = BlockSwizzle ? 2048 : N;
static_assert(M % BM == 0 && N % Stripe == 0 && Stripe % BN == 0 && K % TileK == 0 && K / TileK >= Stages - 1);
#ifndef FP16_EXTERNAL_REFERENCE
constexpr int Smem = Stages * TileK * (BM + BN + BPad) * sizeof(half);
#endif
#endif

void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA line %d: %s\n", line, cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}
#define CHECK(call) check((call), __LINE__)

#if defined(FP16_PACKED_ARGS)
#include "packed.hpp"
#elif defined(FP16_TAIL)
uint32_t *partials;
unsigned *counts;
void prepare_workspace(half *, half *, half *) {
    CHECK(cudaMalloc(&partials, Tail * Slots * 8192 * sizeof(uint32_t)));
    CHECK(cudaMalloc(&counts, Tail * sizeof(unsigned)));
    CHECK(cudaMemset(counts, 0, Tail * sizeof(unsigned)));
}
void release_workspace() {
    CHECK(cudaFree(partials));
    CHECK(cudaFree(counts));
}
#else
void prepare_workspace(half *, half *, half *) {}
void release_workspace() {}
#endif

void launch(const half *a, const half *b, half *c) {
#if defined(FP16_PACKED_ARGS)
    FP16_KERNEL<<<Grid, Threads, Smem>>>(FP16_PACKED_ARGS);
#elif defined(FP16_TAIL)
    dim3 grid(Grid);
    FP16_KERNEL<<<grid, 256, Smem>>>(a, b, c, M, N, K, partials, counts);
#else
#ifdef FP16_RESIDENT
    dim3 grid(FP16_RESIDENT);
#else
    dim3 grid(Stripe / BN, M / BM, N / Stripe);
#endif
    FP16_KERNEL<<<grid, 256, Smem>>>(a, b, c, M, N, K);
#endif
    CHECK(cudaGetLastError());
}

// One thread per FP16 element. A[M,K] and B[K,N] each use size/256 blocks.
// fill<<<size/256,256>>>(dst, size, seed, exact), M=4096, N=K=8192.
__global__ void fill(half *dst, int size, uint32_t seed, bool exact) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    uint32_t x = i ^ seed;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    x ^= x >> 16;
    float value = exact ? ((x & 1) ? 1.f : -1.f) * (1 + ((x >> 1) & 1)) : float(x >> 8) * 0x1p-24f - 0.5f;
    dst[i] = __float2half(value);
}

void init_inputs(half *a, half *b, bool exact) {
    fill<<<M * K / 256, 256>>>(a, M * K, FP16_SEED_A, exact);
    CHECK(cudaGetLastError());
    fill<<<K * N / 256, 256>>>(b, K * N, FP16_SEED_B, exact);
    CHECK(cudaGetLastError());
#ifdef FP16_PACKED_ARGS
    pack_b<<<K * N / 256, 256>>>(b, packed);
    CHECK(cudaGetLastError());
#endif
}

bool validate(half *a, half *b, half *c, float *ref, bool exact) {
    std::vector<half> out(M * N);
    std::vector<float> gold(M * N);
    CHECK(cudaMemcpy(out.data(), c, M * N * sizeof(half), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(gold.data(), ref, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    double err2 = 0, ref2 = 0, max_abs = 0;
    int nonfinite = 0;
    for (int i = 0; i < M * N; ++i) {
        double r = gold[i], diff = __half2float(out[i]) - r;
        if (!std::isfinite(diff)) {
            ++nonfinite;
            continue;
        }
        err2 += diff * diff;
        ref2 += r * r;
        max_abs = std::max(max_abs, std::abs(diff));
    }
    double rel = std::sqrt(err2 / ref2);
    bool ok = nonfinite == 0 && rel <= (exact ? 0.0 : 0.02);
    printf("%s count=%d nonfinite=%d max_abs=%.8g rel_L2=%.8g %s\n",
           exact ? "integer" : "uniform",
           M * N,
           nonfinite,
           max_abs,
           rel,
           ok ? "PASS" : "FAIL");
#if defined(FP16_PACKED_ARGS)
    std::vector<int> state(65536);
    CHECK(cudaMemcpy(state.data(), locks, state.size() * sizeof(int), cudaMemcpyDeviceToHost));
#elif defined(FP16_TAIL)
    std::vector<unsigned> state(Tail);
    CHECK(cudaMemcpy(state.data(), counts, state.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
#endif
#if defined(FP16_PACKED_ARGS) || defined(FP16_TAIL)
    ok &= std::all_of(state.begin(), state.end(), [](auto v) { return v == 0; });
#endif
    return ok;
}

void benchmark(const half *a, const half *b, half *c) {
    constexpr int warmup = 5, runs = 7, batch = 3;
    cudaEvent_t events[runs + 1];
    for (auto &e : events) CHECK(cudaEventCreate(&e));
    for (int i = 0; i < warmup; ++i) launch(a, b, c);
    CHECK(cudaEventRecord(events[0]));
    for (int i = 0; i < runs; ++i) {
        for (int j = 0; j < batch; ++j) launch(a, b, c);
        CHECK(cudaEventRecord(events[i + 1]));
    }
    CHECK(cudaEventSynchronize(events[runs]));
    std::vector<float> ms(runs);
    printf("warmup=%d runs=%d batch=%d samples_ms:", warmup, runs, batch);
    for (int i = 0; i < runs; ++i) {
        CHECK(cudaEventElapsedTime(&ms[i], events[i], events[i + 1]));
        ms[i] /= batch;
        printf(" %.6f", ms[i]);
    }
    std::sort(ms.begin(), ms.end());
    const double median = ms[runs / 2];
    printf("\nmin_ms=%.6f median_ms=%.6f max_ms=%.6f median_TFLOP/s=%.3f\n", ms.front(), median, ms.back(), 2.0 * M * N * K / (median * 1e9));
    for (auto e : events) CHECK(cudaEventDestroy(e));
}
}  // namespace

int main(int argc, char **argv) {
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("%s sm_%d%d M=%d N=%d K=%d FP16 inputs/acc/output stages=%d smem=%d\n", prop.name, prop.major, prop.minor, M, N, K, Stages, Smem);
#ifndef FP16_PACKED_ARGS
    if (Smem > 49152)
#endif
        CHECK(cudaFuncSetAttribute(FP16_KERNEL, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem));
    half *a, *b, *c;
    float *ref;
    CHECK(cudaMalloc(&a, M * K * sizeof(half)));
    CHECK(cudaMalloc(&b, K * N * sizeof(half)));
    CHECK(cudaMalloc(&c, M * N * sizeof(half)));
    prepare_workspace(a, b, c);
    if (argc == 2 && !strcmp(argv[1], "--profile")) {
        init_inputs(a, b, false);
        for (int i = 0; i < 6; ++i) launch(a, b, c);
        CHECK(cudaDeviceSynchronize());
        release_workspace();
        CHECK(cudaFree(c));
        CHECK(cudaFree(b));
        CHECK(cudaFree(a));
        return EXIT_SUCCESS;
    }
    CHECK(cudaMalloc(&ref, M * N * sizeof(float)));
    bool ok = true;
    for (bool exact : {true, false}) {
        init_inputs(a, b, exact);
        CHECK(cudaMemset(c, 0xff, M * N * sizeof(half)));
        launch(a, b, c);
        reference_gemm(a, b, ref, M, N, K);
        ok &= validate(a, b, c, ref, exact);
        if (ok) {
            benchmark(a, b, c);
#ifndef FP16_EXTERNAL_REFERENCE
            ok &= validate(a, b, c, ref, exact);
#endif
        }
    }
    CHECK(cudaFree(ref));
    release_workspace();
    CHECK(cudaFree(c));
    CHECK(cudaFree(b));
    CHECK(cudaFree(a));
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
