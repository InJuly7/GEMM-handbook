// SPDX-License-Identifier: GPL-3.0-only
// q01_lanes | mainline=06_vector_b | baseline=p05_vector_b | direction=coalesced-access | change=共享分块和向量加载后, 单独重排 SIMT 的 B/C 列归属
// 思路来源: LeetCUDA 8cf84d6 · hgemm_mma_stage_swizzle.cu · SM90a · CUDA 12.8
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a q01_lanes.cu -lcublas -o bench && ./bench

#include "../../../benchmark.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// 默认 M=4096, N=8192, K=8192. 输入 A[M,K], B[K,N], 输出 C[M,N], 均为行主序 FP16.
// grid(64,32,1), block(256,1,1) = 8 warps, 每 CTA 处理 128x128x32.
// warp = threadIdx.x / 32, lane = threadIdx.x % 32. 2x4 个 warp 沿 MxN 各算 64x32.
// 每线程算 8x8, lane / 4 选行起点, lane % 4 选择每 8 列中的一对相邻列.
// dim3 grid(Stripe / BN, M / BM, N / Stripe);
// gemm<<<grid, 256, Smem>>>(a, b, c, M, N, K);
__global__ void __launch_bounds__(256) gemm(const half *__restrict__ A, const half *__restrict__ B, half *__restrict__ C, int M, int N, int K) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int row = blockIdx.y * 128, col = blockIdx.x * 128;
    const int wm = (warp % 2) * 64, wn = (warp / 2) * 32;
    const int m = wm + lane / 4;
    if (row >= M || col >= N) return;
    // Two K=16 panels inside one K=32 stage.
    extern __shared__ half smem[];
    half *sa = smem, *sb = smem + 4096;
    constexpr int LDB = 128;
    half2 acc[8][4] = {};
    for (int k = 0; k < K; k += 32) {
        const int ar = tid / 2, ak = tid % 2 * 8;
        const int bk = tid / 16, bn = tid % 16 * 8;
        const int physical = ak;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            half *ad = sa + p * 2048 + ar * 16 + physical;
            half *bd = sb + (p * 16 + bk) * LDB + bn;
            const half *as = A + (row + ar) * K + k + p * 16 + ak;
            const half *bs = B + (k + p * 16 + bk) * N + col + bn;
            *reinterpret_cast<int4 *>(ad) = *reinterpret_cast<const int4 *>(as);
            *reinterpret_cast<int4 *>(bd) = *reinterpret_cast<const int4 *>(bs);
        }
        __syncthreads();
#pragma unroll 4
        for (int t = 0; t < 32; ++t) {
            half2 b[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int n = wn + 8 * j + lane % 4 * 2;
                b[j] = *reinterpret_cast<const half2 *>(&sb[t * LDB + n]);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                half2 a = __half2half2(sa[(t / 16) * 2048 + (m + i * 8) * 16 + t % 16]);
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __hfma2(a, b[j], acc[i][j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = wn + 8 * j + lane % 4 * 2;
            *reinterpret_cast<half2 *>(C + (row + m + i * 8) * N + col + n) = acc[i][j];
        }
    }
}

constexpr int Stages = 1, BM = 128, BN = 128, TileK = 32;
constexpr bool BlockSwizzle = false;
constexpr int BPad = 0;
constexpr int Smem = Stages * TileK * (BM + BN + BPad) * sizeof(half);
constexpr int Stripe = BlockSwizzle ? 2048 : N;
static_assert(M % BM == 0 && N % Stripe == 0 && Stripe % BN == 0 && K % TileK == 0 && K / TileK >= Stages - 1);

int main(int argc, char **argv) {
    if (Smem > 49152) configure_smem(gemm, Smem);
    return benchmark(argc, argv, [](auto a, auto b, auto c) {
        dim3 grid(Stripe / BN, M / BM, N / Stripe);
        gemm<<<grid, 256, Smem>>>(a, b, c, M, N, K);
    }, Stages, Smem);
}
