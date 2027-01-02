// SPDX-License-Identifier: GPL-3.0-only
// p15_next_a | p14_pingpong | software-prefetch | 下一轮开始前先取 A 首片段
// LeetCUDA 8cf84d6 · hgemm_mma_stage_swizzle.cu · SM90a · CUDA 12.8
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a next_a.cu -lcublas -o bench && ./bench

#include "../benchmark.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;\n" ::)
#define CP_ASYNC_WAIT_GROUP(n) asm volatile("cp.async.wait_group %0;\n" ::"n"(n))
#define CP_ASYNC_CA(dst, src, bytes) asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(bytes))
#define LDMATRIX_X4(R0, R1, R2, R3, addr) \
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3) : "r"(addr))
#define LDMATRIX_X2_T(R0, R1, addr) asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(R0), "=r"(R1) : "r"(addr))
#define HMMA16816(RD0, RD1, RA0, RA1, RA2, RA3, RB0, RB1, RC0, RC1)             \
    asm volatile(                                                               \
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, " \
        "%4, %5}, {%6, %7}, {%8, %9};\n"                                        \
        : "=r"(RD0), "=r"(RD1)                                                  \
        : "r"(RA0), "r"(RA1), "r"(RA2), "r"(RA3), "r"(RB0), "r"(RB1), "r"(RC0), "r"(RC1))

// 默认 M=4096, N=8192, K=8192. 输入 A[M,K], B[K,N], 输出 C[M,N], 均为行主序 FP16.
// grid(64,32,1), block(256,1,1) = 8 warps, 每 CTA 处理 128x128x32.
// warp = threadIdx.x / 32, lane = threadIdx.x % 32. 2x4 个 warp 沿 MxN 各算 64x32.
// 每 warp 用 m16n8k16 MMA, 每线程累加 64 个 FP16 值.
// dim3 grid(Stripe / BN, M / BM, N / Stripe);
// gemm<<<grid, 256, Smem>>>(a, b, c, M, N, K);
__global__ void __launch_bounds__(256) gemm(const half *__restrict__ A, const half *__restrict__ B, half *__restrict__ C, int M, int N, int K) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int row = blockIdx.y * 128, col = blockIdx.x * 128;
    const int wm = (warp % 2) * 64, wn = (warp / 2) * 32;
    if (row >= M || col >= N) return;
    constexpr int STAGES = 2;
    // Two K=16 panels inside one K=32 stage.
    extern __shared__ half smem[];
    half *sa = smem, *sb = smem + STAGES * 4096;
    constexpr int LDB = 136;
    auto load_tile = [&](int k, int stage) {
        // 全局列偏移相对 K16 面板起点 (A) 或 CTA 起点 (B).
        // K32 分为两个 K16 面板. 每个面板, 每个线程为每个参与搬运的矩阵复制 8 个 FP16.
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            constexpr int elems = 128 * 16 / 256;
            const int st_smem_A_r = tid / (16 / elems);
            const int st_smem_A_c = tid % (16 / elems) * elems ^ ((st_smem_A_r & 4) << 1);
            const int st_smem_B_r = tid / (128 / elems);
            const int st_smem_B_c = tid % (128 / elems) * elems;
            half *st_smem_A = sa + (p * STAGES + stage) * 2048 + st_smem_A_r * 16 + st_smem_A_c;
            half *st_smem_B = sb + (p * STAGES * 16 + stage * 16 + st_smem_B_r) * LDB + st_smem_B_c;
            const int ld_gmem_A_r = row + tid / (16 / elems);
            const int ld_gmem_A_c = tid % (16 / elems) * elems;
            const int ld_gmem_B_r = k + p * 16 + tid / (128 / elems);
            const int ld_gmem_B_c = tid % (128 / elems) * elems;
            const half *ld_gmem_A = A + ld_gmem_A_r * K + k + p * 16 + ld_gmem_A_c;
            const half *ld_gmem_B = B + ld_gmem_B_r * N + col + ld_gmem_B_c;
            CP_ASYNC_CA(uint32_t(__cvta_generic_to_shared(st_smem_A)), ld_gmem_A, 16);
            CP_ASYNC_CA(uint32_t(__cvta_generic_to_shared(st_smem_B)), ld_gmem_B, 16);
        }
        CP_ASYNC_COMMIT_GROUP();
    };
    // A 的首片跨 stage 预取, B 只在当前面板内使用.
    uint32_t ra[4][4];
    auto read_a = [&](int stage, int p) {
        // 每 lane 读 32 个 A 元素, 每片 8 个 FP16.
        constexpr int elems_A = 4 * 8;
        const half *ap = sa + (p * STAGES + stage) * 2048;
#pragma unroll
        for (int st_reg_A_r = 0; st_reg_A_r < elems_A / 8; ++st_reg_A_r) {
            const int ld_smem_A_r = wm + st_reg_A_r * 16 + lane % 16;
            const int ld_smem_A_c = (lane / 16) * 8 ^ ((ld_smem_A_r & 4) << 1);
            const uint32_t ld_smem_A = __cvta_generic_to_shared(ap + ld_smem_A_r * 16 + ld_smem_A_c);
            LDMATRIX_X4(ra[st_reg_A_r][0], ra[st_reg_A_r][1], ra[st_reg_A_r][2], ra[st_reg_A_r][3], ld_smem_A);
        }
    };
    auto read_b = [&](int stage, int p, auto &rb) {
        // x2.trans 由前 16 个 lane 提供行地址, 全部 lane 每次各收 4 个 FP16.
        constexpr int elems_B = 4 * 4;
        const half *bp = sb + (p * STAGES + stage) * 16 * LDB;
#pragma unroll
        for (int st_reg_B_c = 0; st_reg_B_c < elems_B / 4; ++st_reg_B_c) {
            const int ld_smem_B_r = lane % 16;
            const int ld_smem_B_c = st_reg_B_c * 8;  // warp 内列偏移
            const uint32_t ld_smem_B = __cvta_generic_to_shared(bp + ld_smem_B_r * LDB + wn + ld_smem_B_c);
            LDMATRIX_X2_T(rb[st_reg_B_c][0], rb[st_reg_B_c][1], ld_smem_B);
        }
    };
    uint32_t acc[4][4][2] = {};
    auto issue = [&](const auto &rb) {
#pragma unroll
        for (int ld_reg_A_r = 0; ld_reg_A_r < 4; ++ld_reg_A_r) {
#pragma unroll
            for (int ld_reg_B_c = 0; ld_reg_B_c < 4; ++ld_reg_B_c) {
                const int st_reg_C_r = ld_reg_A_r;
                const int st_reg_C_c = ld_reg_B_c;
                HMMA16816(acc[st_reg_C_r][st_reg_C_c][0], acc[st_reg_C_r][st_reg_C_c][1],
                          ra[ld_reg_A_r][0], ra[ld_reg_A_r][1], ra[ld_reg_A_r][2], ra[ld_reg_A_r][3],
                          rb[ld_reg_B_c][0], rb[ld_reg_B_c][1],
                          acc[st_reg_C_r][st_reg_C_c][0], acc[st_reg_C_r][st_reg_C_c][1]);
            }
        }
    };
    auto compute_tile = [&](int stage) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            if (p) read_a(stage, p);
            uint32_t rb[4][2];
            read_b(stage, p, rb);
            issue(rb);
        }
    };
    // One group per K=32 tile. A CTA barrier also protects stage reuse.
    const int tiles = K / 32;
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) load_tile(i * 32, i);
    CP_ASYNC_WAIT_GROUP(0);
    __syncthreads();
    read_a(0, 0);
    for (int i = STAGES - 1; i < tiles; ++i) {
        load_tile(i * 32, i % STAGES);
        compute_tile((i + 1) % STAGES);
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
        read_a((i + 2) % STAGES, 0);
    }
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        compute_tile((tiles - STAGES + 1 + i) % STAGES);
        if (i + 1 < STAGES - 1) {
            read_a((tiles - STAGES + 2 + i) % STAGES, 0);
        }
    }
    // 每线程 4x4 个 C 片段. 每片两对 FP16, 两行相隔 8.
    constexpr int elems_C = 4 * 4 * 4;
#pragma unroll
    for (int ld_reg_C_r = 0; ld_reg_C_r < 4; ++ld_reg_C_r) {
#pragma unroll
        for (int ld_reg_C_c = 0; ld_reg_C_c < elems_C / (4 * 4); ++ld_reg_C_c) {
            const int m = wm + lane / 4;
            const int st_gmem_C_r = row + m + 16 * ld_reg_C_r;
            const int st_gmem_C_c = lane % 4 * 2;  // 当前 8 列片段内的列偏移
            const int st_gmem_C = st_gmem_C_r * N + col + wn + ld_reg_C_c * 8 + st_gmem_C_c;
            *reinterpret_cast<uint32_t *>(C + st_gmem_C) = acc[ld_reg_C_r][ld_reg_C_c][0];
            *reinterpret_cast<uint32_t *>(C + st_gmem_C + 8 * N) = acc[ld_reg_C_r][ld_reg_C_c][1];
        }
    }
}

constexpr int Stages = 2, BM = 128, BN = 128, TileK = 32;
constexpr bool BlockSwizzle = false;
constexpr int BPad = 8;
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
