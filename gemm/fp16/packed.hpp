// SPDX-License-Identifier: GPL-3.0-only
#pragma once

// Included inside the benchmark's private namespace. The CUDA kernel selects
// the physical B layout and the tensor maps it consumes, outside event timing.
half *packed, *scale;
int *locks;

// FP16 B[K,N] -> packed[N,K] or packed[K/8,N,8]. Grid 262144, block 256.
// One thread per half. M=4096, N=K=8192. pack_b<<<K*N/256,256>>>(b,packed);
__global__ void pack_b(const half *src, half *dst) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = i / N, n = i % N;
#ifdef FP16_FLAT_B
    dst[((k / 8) * N + n) * 8 + k % 8] = src[i];
#else
    dst[n * K + k] = src[i];
#endif
}

#ifdef FP16_TMA_A
CUtensorMap mapA, mapB, mapC, mapS;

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
#endif

void prepare_workspace(half *a, half *b, half *c) {
    CHECK(cudaMalloc(&packed, K * N * sizeof(half)));
    CHECK(cudaMalloc(&scale, N * sizeof(half)));
    std::vector<half> ones(N, __float2half(1.f));
    CHECK(cudaMemcpy(scale, ones.data(), 2 * N, cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&locks, 65536 * sizeof(int)));
    CHECK(cudaMemset(locks, 0, 65536 * sizeof(int)));
#ifdef FP16_TMA_A
#ifdef FP16_PLAIN_A
    mapA = descriptor(a, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, {8, M, K / 8}, {2 * K, 16}, {8, BM, 4});
#else
    mapA = descriptor(a, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, {K, M}, {2 * K}, {32, BM}, CU_TENSOR_MAP_SWIZZLE_64B);
#endif
#endif
#ifdef FP16_TMA_B
    mapB = descriptor(packed,
                      CU_TENSOR_MAP_DATA_TYPE_INT32,
                      {64, N / WN, WN / 16, K / 8, 1},
                      {WN * 16, 256, N * 16, N * K * 2},
                      {64, BN / WN, WN / 16, 4, 1});
#endif
#ifdef FP16_TMA_SCALE
    mapS = descriptor(scale, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, {16, N / 16, 1, 1}, {32, 2 * N, 2 * N}, {16, BN / 16, 1, 1});
#endif
#ifdef FP16_TMA_C
    mapC = descriptor(c,
                      CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
                      {64, M, N / 64},
                      {2 * N, 128},
                      {64, BM, BN / 64},
#ifdef FP16_PLAIN_C
                      CU_TENSOR_MAP_SWIZZLE_NONE);
#else
                      CU_TENSOR_MAP_SWIZZLE_128B);
#endif
#endif
}

void release_workspace() {
    CHECK(cudaFree(packed));
    CHECK(cudaFree(scale));
    CHECK(cudaFree(locks));
}
