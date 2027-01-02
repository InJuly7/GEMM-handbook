// SPDX-License-Identifier: GPL-3.0-only
#define main project_main
#include "shared/main.cu"
#undef main
#include <cublas_v2.h>

static cublasHandle_t handle;
extern "C" int setup() {
    CHECK(cudaFuncSetAttribute(gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem));
    return cublasCreate(&handle);
}
extern "C" int finish() { return cublasDestroy(handle); }

extern "C" void inputs(half *a, half *b, int exact) { init_inputs(a, b, exact); }
extern "C" void reference(half *a, half *b, float *ref) { reference_gemm(a, b, ref, M, N, K); }
extern "C" void project(half *a, half *b, half *c) {
    dim3 grid(Stripe / BN, M / BM, N / Stripe);
    gemm<<<grid, 256, Smem>>>(a, b, c, M, N, K);
    CHECK(cudaGetLastError());
}

extern "C" int blas(half *a, half *b, half *c) {
    const half alpha = __float2half(1.f), beta = __float2half(0.f);
    return cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                        &alpha, b, CUDA_R_16F, N, a, CUDA_R_16F, K,
                        &beta, c, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT);
}
