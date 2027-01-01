// SPDX-License-Identifier: GPL-3.0-only
// smem_tiling | mainline=- | baseline=simt_coalesced | direction=shared-memory-staging
// change=每个 CTA 协作搬运 K=32, 跨 warp 复用 A/B.
// 思路来源: LeetCUDA 8cf84d6, kernels/hgemm/mma/swizzle/hgemm_mma_stage_swizzle.cu
#pragma once

#include "../instructions.hpp"

__global__ void __launch_bounds__(256)
    hgemm_smem_tiling(const half *__restrict__ A, const half *__restrict__ B, half *__restrict__ C, int M, int N, int K) {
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
        // Each thread copies 8 scalars per operand and panel.
#pragma unroll
        for (int p = 0; p < 2; ++p) {
#pragma unroll
            for (int x = tid; x < 2048; x += 256) {
                sa[p * 2048 + x] = A[(row + x / 16) * K + k + p * 16 + x % 16];
                sb[p * 2048 + x] = B[(k + p * 16 + x / 128) * N + col + x % 128];
            }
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
