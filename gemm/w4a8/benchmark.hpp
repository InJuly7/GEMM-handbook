// SPDX-License-Identifier: Apache-2.0
// Humming 2c3631b. Shared host driver for the fixed dense W4A8 specialization.
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdint>

#ifndef W4A8_SEED
#define W4A8_SEED 1729u
#endif

constexpr int M = 4096, N = 8192, K = 8192;

#define CHECK(expr)                                                               \
    do {                                                                          \
        auto err = (expr);                                                        \
        if (int(err) != 0) {                                                      \
            fprintf(stderr, "%s failed (%d) at %d\n", #expr, int(err), __LINE__); \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

template <class T>
T *allocate(size_t count) {
    T *p;
    CHECK(cudaMalloc(&p, count * sizeof(T)));
    return p;
}
__device__ unsigned hash32(unsigned x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}
// 每线程生成 A 的一个 E4M3 值. AS 是每个 token 一个 FP32 尺度.
__global__ void init_a(__nv_fp8_e4m3 *a, float *af, float *as, bool mixed) {
    const unsigned elem = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned st_gmem_A_r = elem / K;
    const unsigned st_gmem_A_c = elem % K;
    const unsigned v = hash32(elem ^ W4A8_SEED);
    const float x = mixed ? float(v >> 8) * 0x1p-23f - 1.f : ((v & 1) ? 1.f : -1.f);
    const auto rounded = __nv_fp8_e4m3(x);
    a[st_gmem_A_r * K + st_gmem_A_c] = rounded;
    const unsigned st_gmem_AF_r = st_gmem_A_r;
    const unsigned st_gmem_AF_c = st_gmem_A_c;
    af[st_gmem_AF_r * K + st_gmem_AF_c] = float(rounded);
    if (elem < M) {
        const unsigned st_gmem_AS_r = elem;
        as[st_gmem_AS_r] = 1.f;
    }
}

// 每线程生成 B 的 8 个 E2M1, 打包成一个 uint32. 每四个线程共享一个尺度.
// bf 是未重排的 FP32 参考. BS 的预排先按组号分行, 每 64 列做一次 8x8 转置.
template <bool Plain>
__global__ void init_b(unsigned *raw, unsigned char *scales, float *bs2, float *bf, bool mixed) {
    constexpr unsigned elems = 8;
    const unsigned word = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned st_gmem_B_r = word / (K / elems);
    const unsigned st_gmem_B_c = word % (K / elems);
    const unsigned e = mixed ? 1 + hash32((word / 4) ^ W4A8_SEED) % 12 : 1;
    if (word % 4 == 0) {
        const unsigned st_gmem_BS_r = st_gmem_B_c / 4;
        const unsigned st_gmem_BS_c = Plain ? st_gmem_B_r : (st_gmem_B_r / 64) * 64 + (st_gmem_B_r % 8) * 8 + (st_gmem_B_r % 64) / 8;
        scales[st_gmem_BS_r * N + st_gmem_BS_c] = e;
    }
    if (word == 0) *bs2 = mixed ? 0x1p-12f : 0.5f;
    constexpr float mag[] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    unsigned packed = 0;
#pragma unroll
    for (unsigned j = 0; j < elems; ++j) {
        const unsigned st_gmem_BF_r = st_gmem_B_r;
        const unsigned st_gmem_BF_c = st_gmem_B_c * elems + j;
        const unsigned x = hash32((word * elems + j) ^ 0x9e3779b9u ^ (W4A8_SEED ^ 1729u));
        const unsigned q = mixed ? x & 15u : (x & 8u) | 2u;
        bf[st_gmem_BF_r * K + st_gmem_BF_c] =
            ((q & 8) ? -1.f : 1.f) * mag[q & 7] * ldexpf(1.f, mixed ? int(e) - 12 : 0);
        packed |= (q == 8 ? 0 : q) << (j * 4);
    }
    raw[st_gmem_B_r * (K / elems) + st_gmem_B_c] = packed;
}

// B 的 K32 x N32 片段由一个 warp 预排. 每线程写 4 个字, 对应相隔 8 的四行.
// 每字先取本 lane 的 4 个 K 元素, 再取 K+16 的 4 个. 模式 2 把两半的符号交错放到 bit 3/7.
template <bool Interleave>
__global__ void pack_b(const unsigned *raw, unsigned *packed) {
    const unsigned lane = threadIdx.x;
    const unsigned st_gmem_B_r = blockIdx.y;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned ld_gmem_Q_r = blockIdx.x * 32 + 8 * i + lane / 4;
        const unsigned ld_gmem_Q_c = blockIdx.y * 4 + lane % 4 / 2;
        const unsigned shift = (lane & 1) * 16;
        unsigned q = (raw[ld_gmem_Q_r * (K / 8) + ld_gmem_Q_c] >> shift) & 0xffff;
        q |= (raw[ld_gmem_Q_r * (K / 8) + ld_gmem_Q_c + 2] >> shift) << 16;
        if constexpr (Interleave) {
            unsigned mixed = q & 0x77777777u;
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                const unsigned src = 4 * (j % 2) + j / 2;
                mixed |= ((q >> (4 * src)) & 8u) << (4 * j);
            }
            q = mixed;
        }
        const unsigned st_gmem_B_c = (blockIdx.x * 32 + lane) * 4 + i;
        packed[st_gmem_B_r * (N * 4) + st_gmem_B_c] = q;
    }
}

CUtensorMap descriptor(void *ptr,
                       CUtensorMapDataType type,
                       std::initializer_list<cuuint64_t> dims,
                       std::initializer_list<cuuint64_t> strides,
                       std::initializer_list<unsigned> box,
                       CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_NONE) {
    CUtensorMap result{};
    unsigned step[] = {1, 1, 1, 1, 1};
    CUresult err = cuTensorMapEncodeTiled(&result,
                                          type,
                                          dims.size(),
                                          ptr,
                                          dims.begin(),
                                          strides.begin(),
                                          box.begin(),
                                          step,
                                          CU_TENSOR_MAP_INTERLEAVE_NONE,
                                          sw,
                                          CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (err != CUDA_SUCCESS) {
        fprintf(stderr, "descriptor failed %d\n", int(err));
        exit(2);
    }
    return result;
}

enum class Packing { Interleaved, NaturalSigns, RawNK };

template <Packing Layout = Packing::Interleaved, bool PlainScale = false, class Prepare>
int benchmark(int argc, char **argv, int grid, int threads, int smem, Prepare prepare) {
    if (argc < 2 || argc > 3 || (strcmp(argv[1], "unit") && strcmp(argv[1], "mixed"))) {
        fprintf(stderr, "usage: bench unit|mixed [--profile|--save=FILE|--compare=FILE]\n");
        return 2;
    }
    const bool mixed = !strcmp(argv[1], "mixed");
    const char *option = argc == 3 ? argv[2] : "";
    const bool profile = !strcmp(option, "--profile");
    if (*option && !profile && strncmp(option, "--save=", 7) && strncmp(option, "--compare=", 10)) return 2;
    printf("seed=%u\n", unsigned(W4A8_SEED));
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("%s M=%d N=%d K=%d grid=%d threads=%d smem=%d case=%s\n", prop.name, M, N, K, grid, threads, smem, argv[1]);
    auto a = allocate<__nv_fp8_e4m3>(M * K);
    auto raw = allocate<unsigned>(N * K / 8), b = allocate<unsigned>(N * K / 8);
    auto c = allocate<half>(M * N);
    auto bs = allocate<unsigned char>(N * K / 32);
    auto as = allocate<float>(M), bs2 = allocate<float>(1);
    auto af = allocate<float>(M * K), bf = allocate<float>(N * K), ref = allocate<float>(M * N);
    init_a<<<M * K / 256, 256>>>(a, af, as, mixed);
    init_b<PlainScale><<<N * K / (8 * 256), 256>>>(raw, bs, bs2, bf, mixed);
    if constexpr (Layout == Packing::RawNK)
        CHECK(cudaMemcpy(b, raw, N * K / 2, cudaMemcpyDeviceToDevice));
    else
        pack_b<Layout == Packing::Interleaved><<<dim3(N / 32, K / 32), 32>>>(raw, b);
    CHECK(cudaGetLastError());
    cublasHandle_t h;
    CHECK(cublasCreate(&h));
    float alpha = 1.f, beta = 0.f;
    CHECK(cublasGemmEx(h,
                       CUBLAS_OP_T,
                       CUBLAS_OP_N,
                       N,
                       M,
                       K,
                       &alpha,
                       bf,
                       CUDA_R_32F,
                       K,
                       af,
                       CUDA_R_32F,
                       K,
                       &beta,
                       ref,
                       CUDA_R_32F,
                       N,
                       CUBLAS_COMPUTE_32F_PEDANTIC,
                       CUBLAS_GEMM_DEFAULT));
    CHECK(cublasDestroy(h));
    auto launch = prepare(a, b, c, as, bs, bs2);
    std::vector<float> reference(M * N);
    std::vector<half> output(M * N), gold;
    CHECK(cudaMemcpy(reference.data(), ref, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    if (!strncmp(option, "--compare=", 10)) {
        gold.resize(M * N);
        auto file = fopen(option + 10, "rb");
        if (!file || fread(gold.data(), sizeof(half), M * N, file) != M * N || fgetc(file) != EOF) return 3;
        fclose(file);
    }
    auto verify = [&]() {
        CHECK(cudaMemcpy(output.data(), c, M * N * sizeof(half), cudaMemcpyDeviceToHost));
        double peak = 0, norm = 0, error = 0;
        for (int i = 0; i < M * N; ++i) {
            double d = double(__half2float(output[i])) - reference[i];
            if (!std::isfinite(d)) {
                fprintf(stderr, "nonfinite %d\n", i);
                exit(4);
            }
            peak = std::max(peak, std::abs(d));
            error += d * d;
            norm += double(reference[i]) * reference[i];
        }
        double rel = sqrt(error / norm);
        bool exact = gold.empty() || !memcmp(output.data(), gold.data(), M * N * sizeof(half));
        printf("count=%d max_abs=%.9g rel_l2=%.9g upstream=%s\n", M * N, peak, rel, gold.empty() ? "reference" : exact ? "exact" : "mismatch");
        if (!exact || !(rel <= (mixed ? 0.003 : 0.) && peak <= (mixed ? 2. : 0.))) exit(5);
    };
    CHECK(cudaMemset(c, 255, M * N * sizeof(half)));
    launch();
    verify();
    if (!strncmp(option, "--save=", 7)) {
        auto file = fopen(option + 7, "wb");
        if (!file || fwrite(output.data(), sizeof(half), M * N, file) != M * N || fclose(file)) return 3;
    }
    for (int i = 1; i < 5; ++i) launch();
    if (profile) {
        launch();
        CHECK(cudaDeviceSynchronize());
        return 0;
    }
    cudaEvent_t event[8];
    for (auto &e : event) CHECK(cudaEventCreate(&e));
    for (int i = 0; i < 7; ++i) {
        CHECK(cudaEventRecord(event[i]));
        for (int j = 0; j < 3; ++j) launch();
    }
    CHECK(cudaEventRecord(event[7]));
    CHECK(cudaEventSynchronize(event[7]));
    printf("warmup=5 runs=7 batch=3 samples_us:");
    for (int i = 0; i < 7; ++i) {
        float ms;
        CHECK(cudaEventElapsedTime(&ms, event[i], event[i + 1]));
        printf(" %.6f", double(ms) * 1000 / 3);
    }
    printf("\n");
    verify();
    for (auto e : event) CHECK(cudaEventDestroy(e));
    for (auto ptr : std::vector<void *>{a, b, c, raw, bs, as, bs2, af, bf, ref}) CHECK(cudaFree(ptr));
    return 0;
}
