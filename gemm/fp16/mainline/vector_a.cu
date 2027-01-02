// SPDX-License-Identifier: GPL-3.0-only
// p04_vector_a | p03_stage_b | vectorized-load-store | A 的协作搬运改用 16 B 向量
// LeetCUDA 8cf84d6 · hgemm_mma_stage_swizzle.cu · SM90a · CUDA 12.8
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a vector_a.cu -lcublas -o bench && ./bench

#include "../benchmark.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// 默认 M=4096, N=8192, K=8192. 输入 A[M,K], B[K,N], 输出 C[M,N], 均为行主序 FP16.
// grid(64,32,1), block(256,1,1) = 8 warps, 每 CTA 处理 128x128x32.
// warp = threadIdx.x / 32, lane = threadIdx.x % 32. 2x4 个 warp 沿 MxN 各算 64x32.
// 每线程算 8x8, lane / 4 选行起点, lane % 4 选择连续 8 列.
// dim3 grid(Stripe / BN, M / BM, N / Stripe);
// gemm<<<grid, 256, Smem>>>(a, b, c, M, N, K);
__global__ void __launch_bounds__(256) gemm(const half *__restrict__ A, const half *__restrict__ B, half *__restrict__ C, int M, int N, int K) {
    const int tid = threadIdx.x;
    const int lane = tid % 32, warp = tid / 32;
    // 全局列坐标相对当前 CTA 的列或 K 面板起点.
    const int row = blockIdx.y * 128, col = blockIdx.x * 128;
    // warp 起点和 lane 行号供累加与写回共用.
    const int wm = (warp % 2) * 64, wn = (warp / 2) * 32;
    const int m = wm + lane / 4;
    if (row >= M || col >= N) return;

    // 每线程 8x8 个输出, 相邻两个 FP16 共用一个 half2.
    constexpr int rows = 8, cols = 8, pair = 2;
    half2 acc[rows][cols / pair] = {};
    for (int k = 0; k < K; k += 32) {
        extern __shared__ half smem[];
        half *sa = smem;
        half *sb = smem + 4096;
        constexpr int LDB = 128;
        // K32 分为两个 K16 面板. 每个面板, 每个线程为每个参与搬运的矩阵复制 8 个 FP16.
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            constexpr int elems = 128 * 16 / 256;
            {
                const int ld_gmem_A_r = row + tid / (16 / elems);
                const int ld_gmem_A_c = tid % (16 / elems) * elems;
                const half *ld_gmem_A = A + ld_gmem_A_r * K + k + p * 16 + ld_gmem_A_c;
                const int st_smem_A_r = tid / (16 / elems);
                const int st_smem_A_c = tid % (16 / elems) * elems;
                half *st_smem_A = sa + p * 2048 + st_smem_A_r * 16 + st_smem_A_c;
                *reinterpret_cast<int4 *>(st_smem_A) = *reinterpret_cast<const int4 *>(ld_gmem_A);
            }
            // 标量路径中同一线程相邻两次搬运相隔 256 个元素.
#pragma unroll
            for (int x = tid; x < elems * 256; x += 256) {
                const int ld_gmem_B_r = k + p * 16 + x / 128;
                const int ld_gmem_B_c = x % 128;
                const int st_smem_B_r = x / 128;
                const int st_smem_B_c = x - st_smem_B_r * LDB;
                sb[p * 2048 + (st_smem_B_r * LDB + st_smem_B_c)] = B[ld_gmem_B_r * N + col + ld_gmem_B_c];
            }
        }
        __syncthreads();

#pragma unroll 4
        for (int t = 0; t < 32; ++t) {
            half2 b[cols / pair];
#pragma unroll
            for (int st_reg_B_c = 0; st_reg_B_c < cols / pair; ++st_reg_B_c) {
                const int ld_smem_B_r = t;
                const int ld_smem_B_c = wn + lane % 4 * cols + pair * st_reg_B_c;
                b[st_reg_B_c] = *reinterpret_cast<const half2 *>(&sb[ld_smem_B_r * LDB + ld_smem_B_c]);
            }
#pragma unroll
            for (int st_reg_C_r = 0; st_reg_C_r < rows; ++st_reg_C_r) {
                const int ld_smem_A_r = m + st_reg_C_r * 8;
                const int ld_smem_A_c = t % 16;
                const half2 a = __half2half2(sa[(t / 16) * 2048 + ld_smem_A_r * 16 + ld_smem_A_c]);
#pragma unroll
                for (int ld_reg_B_c = 0; ld_reg_B_c < cols / pair; ++ld_reg_B_c) {
                    const int st_reg_C_c = ld_reg_B_c;
                    acc[st_reg_C_r][st_reg_C_c] = __hfma2(a, b[ld_reg_B_c], acc[st_reg_C_r][st_reg_C_c]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ld_reg_C_r = 0; ld_reg_C_r < rows; ++ld_reg_C_r) {
#pragma unroll
        for (int ld_reg_C_c = 0; ld_reg_C_c < cols / pair; ++ld_reg_C_c) {
            const int st_gmem_C_c = wn + lane % 4 * cols + pair * ld_reg_C_c;
            const int st_gmem_C_r = row + m + ld_reg_C_r * 8;
            *reinterpret_cast<half2 *>(C + st_gmem_C_r * N + col + st_gmem_C_c) = acc[ld_reg_C_r][ld_reg_C_c];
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
