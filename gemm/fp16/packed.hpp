// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "benchmark.hpp"
#include <cuda.h>

namespace {
enum class BLayout { Transposed, K8 };
enum class Maps { None, A, AB, ABScale, ABScaleC };
enum class Plain { None, A, C };

// FP16 B[K,N] -> packed[N,K] or packed[K/8,N,8]. Grid 262144, block 256.
// One thread per half. M=4096, N=K=8192. pack_b<Layout><<<K*N/256,256>>>(b,packed);
template <BLayout Layout>
__global__ void pack_b(const half *src, half *dst) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = i / N, n = i % N;
    if constexpr (Layout == BLayout::K8)
        dst[((k / 8) * N + n) * 8 + k % 8] = src[i];
    else
        dst[n * K + k] = src[i];
}

// Only TMA specializations instantiate the driver API call.
inline CUtensorMap descriptor(void *ptr,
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

template <BLayout Layout, int BM, int BN, int WN, Maps Tma = Maps::None, Plain Unswizzled = Plain::None>
struct PackedWorkspace {
    half *packed, *scale;
    int *locks;
    CUtensorMap mapA, mapB, mapC, mapS;

    void prepare(half *b) {
        pack_b<Layout><<<K * N / 256, 256>>>(b, packed);
        CHECK(cudaGetLastError());
    }
    bool valid() const {
        std::vector<int> state(65536);
        CHECK(cudaMemcpy(state.data(), locks, state.size() * sizeof(int), cudaMemcpyDeviceToHost));
        return std::all_of(state.begin(), state.end(), [](int v) { return v == 0; });
    }
    void allocate(half *a, half *, half *c) {
        CHECK(cudaMalloc(&packed, K * N * sizeof(half)));
        CHECK(cudaMalloc(&scale, N * sizeof(half)));
        std::vector<half> ones(N, __float2half(1.f));
        CHECK(cudaMemcpy(scale, ones.data(), 2 * N, cudaMemcpyHostToDevice));
        CHECK(cudaMalloc(&locks, 65536 * sizeof(int)));
        CHECK(cudaMemset(locks, 0, 65536 * sizeof(int)));
        if constexpr (Tma >= Maps::A) {
            if constexpr (Unswizzled == Plain::A)
                mapA = descriptor(a, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, {8, M, K / 8}, {2 * K, 16}, {8, BM, 4});
            else
                mapA = descriptor(a, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, {K, M}, {2 * K}, {32, BM}, CU_TENSOR_MAP_SWIZZLE_64B);
        }
        if constexpr (Tma >= Maps::AB)
            mapB = descriptor(packed, CU_TENSOR_MAP_DATA_TYPE_INT32, {64, N / WN, WN / 16, K / 8, 1},
                              {WN * 16, 256, N * 16, N * K * 2}, {64, BN / WN, WN / 16, 4, 1});
        if constexpr (Tma >= Maps::ABScale)
            mapS = descriptor(scale, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, {16, N / 16, 1, 1},
                              {32, 2 * N, 2 * N}, {16, BN / 16, 1, 1});
        if constexpr (Tma >= Maps::ABScaleC)
            mapC = descriptor(c, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, {64, M, N / 64}, {2 * N, 128}, {64, BM, BN / 64},
                              Unswizzled == Plain::C ? CU_TENSOR_MAP_SWIZZLE_NONE : CU_TENSOR_MAP_SWIZZLE_128B);
    }
    void release() {
        CHECK(cudaFree(packed));
        CHECK(cudaFree(scale));
        CHECK(cudaFree(locks));
    }
};
}  // namespace
