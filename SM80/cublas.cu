// SPDX-License-Identifier: GPL-3.0-only
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>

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
