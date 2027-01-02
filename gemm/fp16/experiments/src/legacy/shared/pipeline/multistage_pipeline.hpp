// SPDX-License-Identifier: GPL-3.0-only
// multistage_pipeline | mainline=- | baseline=smem_double_buffer | direction=multistage-pipeline
// change=三级环形缓冲和 wait_group 1, 增加在途请求.
// 思路来源: LeetCUDA 8cf84d6, kernels/hgemm/mma/swizzle/hgemm_mma_stage_swizzle.cu
#pragma once

#include "../instructions.hpp"

// 默认 M=4096, N=8192, K=8192. 输入 A[M,K], B[K,N], 输出 C[M,N], 均为行主序 FP16.
// grid(64,32,1), block(256,1,1) = 8 warps, 每 CTA 处理 128x128x32.
// warp = threadIdx.x / 32, lane = threadIdx.x % 32. 2x4 个 warp 沿 MxN 各算 64x32.
// 每 warp 用 m16n8k16 MMA, 每线程累加 64 个 FP16 值.
// 由 launch.hpp 选定 gemm 别名, 以下为默认实例.
// dim3 grid(Stripe / BN, M / BM, N / Stripe);
// gemm<<<grid, 256, Smem>>>(a, b, c, M, N, K);
__global__ void __launch_bounds__(256)
    hgemm_multistage_pipeline(const half *__restrict__ A, const half *__restrict__ B, half *__restrict__ C, int M, int N, int K) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int row = blockIdx.y * 128, col = blockIdx.x * 128;
    const int wm = (warp % 2) * 64, wn = (warp / 2) * 32;
    const int m = wm + lane / 4;
    if (row >= M || col >= N) return;
    constexpr int STAGES = 3;
    // Two K=16 panels inside one K=32 stage.
    extern __shared__ half smem[];
    half *sa = smem, *sb = smem + STAGES * 4096;
    constexpr int LDB = 136;
    auto load_tile = [&](int k, int stage) {
        const int ar = tid / 2, ak = tid % 2 * 8;
        const int bk = tid / 16, bn = tid % 16 * 8;
        const int physical = ak ^ ((ar & 4) << 1);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            half *ad = sa + (p * STAGES + stage) * 2048 + ar * 16 + physical;
            half *bd = sb + (p * STAGES * 16 + stage * 16 + bk) * LDB + bn;
            const half *as = A + (row + ar) * K + k + p * 16 + ak;
            const half *bs = B + (k + p * 16 + bk) * N + col + bn;
            CP_ASYNC_CG_L2_128B(uint32_t(__cvta_generic_to_shared(ad)), as, 16);
            CP_ASYNC_CG_L2_128B(uint32_t(__cvta_generic_to_shared(bd)), bs, 16);
        }
        CP_ASYNC_COMMIT_GROUP();
    };
    uint32_t acc[4][4][2] = {};
    auto compute_tile = [&](int stage) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const half *ap = sa + (p * STAGES + stage) * 2048;
            const half *bp = sb + (p * STAGES + stage) * 16 * LDB;
            uint32_t ra[4][4], rb[4][2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = wm + i * 16 + lane % 16, c = (lane / 16) * 8;
                uint32_t addr = __cvta_generic_to_shared(ap + r * 16 + (c ^ ((r & 4) << 1)));
                LDMATRIX_X4(ra[i][0], ra[i][1], ra[i][2], ra[i][3], addr);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t addr = __cvta_generic_to_shared(bp + (lane % 16) * LDB + wn + j * 8);
                LDMATRIX_X2_T(rb[j][0], rb[j][1], addr);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    HMMA16816(acc[i][j][0], acc[i][j][1], ra[i][0], ra[i][1], ra[i][2], ra[i][3], rb[j][0], rb[j][1], acc[i][j][0], acc[i][j][1]);
                }
            }
        }
    };
    // One group per K=32 tile. A CTA barrier also protects stage reuse.
    const int tiles = K / 32;
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) load_tile(i * 32, i);
    CP_ASYNC_WAIT_GROUP(STAGES - 2);
    __syncthreads();
    for (int i = STAGES - 1; i < tiles; ++i) {
        load_tile(i * 32, i % STAGES);
        compute_tile((i + 1) % STAGES);
        CP_ASYNC_WAIT_GROUP(STAGES - 2);
        __syncthreads();
    }
    if constexpr (STAGES > 2) {
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) compute_tile((tiles - STAGES + 1 + i) % STAGES);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int offset = (row + m + 16 * i) * N + col + wn + j * 8 + lane % 4 * 2;
            *reinterpret_cast<uint32_t *>(C + offset) = acc[i][j][0];
            *reinterpret_cast<uint32_t *>(C + offset + 8 * N) = acc[i][j][1];
        }
    }
}
