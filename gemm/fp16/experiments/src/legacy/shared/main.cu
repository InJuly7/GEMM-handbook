// SPDX-License-Identifier: GPL-3.0-only
// From SM80: nvcc -std=c++17 -O3 -arch=sm_80 -DHGEMM_cp_async main.cu cublas.cu -lcublas -o bench
#define FP16_EXTERNAL_REFERENCE
#ifdef FP16_SCRATCH
#include "benchmark.hpp"
#else
#include "../../../../benchmark.hpp"
#endif

#include "launch.hpp"

constexpr int Stripe = BlockSwizzle ? 2048 : N;
static_assert(M % BM == 0 && N % Stripe == 0 && Stripe % BN == 0 && K % TileK == 0 && K / TileK >= Stages - 1);

int main(int argc, char **argv) {
    if (Smem > 49152) configure_smem(gemm, Smem);
    return benchmark(argc, argv, [](auto a, auto b, auto c) {
        dim3 grid(Stripe / BN, M / BM, N / Stripe);
        gemm<<<grid, 256, Smem>>>(a, b, c, M, N, K);
    }, Stages, Smem);
}
