// SPDX-License-Identifier: GPL-3.0-only
// simt_coalesced | mainline=- | baseline=simt_half2 | direction=coalesced-access
// change=相邻 lane 分担连续 half2, 减少 B/C 扇区请求.
// 思路来源: LeetCUDA 8cf84d6, kernels/hgemm/mma/swizzle/hgemm_mma_stage_swizzle.cu
#pragma once

#include "../instructions.hpp"

__global__ void __launch_bounds__(256)
    hgemm_simt_coalesced(const half *__restrict__ A, const half *__restrict__ B, half *__restrict__ C, int M, int N, int K) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int row = blockIdx.y * 128, col = blockIdx.x * 128;
    const int wm = (warp % 2) * 64, wn = (warp / 2) * 32;
    const int m = wm + lane / 4;
    if (row >= M || col >= N) return;
    half2 acc[8][4] = {};
    for (int k = 0; k < K; k += 32) {
#pragma unroll 4
        for (int t = 0; t < 32; ++t) {
            half2 b[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int n = wn + 8 * j + lane % 4 * 2;
                b[j] = *reinterpret_cast<const half2 *>(&B[(k + t) * N + col + n]);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                half2 a = __half2half2(A[(row + m + i * 8) * K + k + t]);
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __hfma2(a, b[j], acc[i][j]);
            }
        }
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
