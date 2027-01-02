// SPDX-License-Identifier: GPL-3.0-only
// l29_copy_order | mainline=- | baseline=l28_reuse | direction=instruction-level-parallelism | change=按上游顺序先发 A 两片再发 B 两片, 仍为一个组
// 思路来源: LeetCUDA 8cf84d6 · hgemm_mma_stage_swizzle.cu · SM90a · CUDA 12.8
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a l29_copy_order.cu -lcublas -o bench && ./bench

#include "../../../benchmark.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;\n" ::)
#define CP_ASYNC_WAIT_GROUP(n) asm volatile("cp.async.wait_group %0;\n" ::"n"(n))
#define CP_ASYNC_CG(dst, src, bytes) asm volatile("cp.async.cg.shared.global [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(bytes))
#define CP_ASYNC_CG_L2_128B(dst, src, bytes) asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(bytes))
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
// grid(16,32,4), block(256,1,1) = 8 warps, 每 CTA 处理 128x128x32.
// warp = threadIdx.x / 32, lane = threadIdx.x % 32. 2x4 个 warp 沿 MxN 各算 64x32.
// 每 warp 用 m16n8k16 MMA, 每线程累加 64 个 FP16 值.
// dim3 grid(Stripe / BN, M / BM, N / Stripe);
// gemm<<<grid, 256, Smem>>>(a, b, c, M, N, K);
__global__ void __launch_bounds__(256) gemm(const half *__restrict__ A, const half *__restrict__ B, half *__restrict__ C, int M, int N, int K) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int row = blockIdx.y * 128, col = (blockIdx.z * gridDim.x + blockIdx.x) * 128;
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
            const half *as = A + (row + ar) * K + k + p * 16 + ak;
            CP_ASYNC_CG_L2_128B(uint32_t(__cvta_generic_to_shared(ad)), as, 16);
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            half *bd = sb + (p * STAGES * 16 + stage * 16 + bk) * LDB + bn;
            const half *bs = B + (k + p * 16 + bk) * N + col + bn;
            CP_ASYNC_CG_L2_128B(uint32_t(__cvta_generic_to_shared(bd)), bs, 16);
        }
        CP_ASYNC_COMMIT_GROUP();
    };
    uint32_t acc[4][4][2] = {};
    uint32_t RA[2][4][4], RB[2][4][2];
    auto read_a = [&](int stage, int p) {
        auto &ra = RA[p];
        const half *ap = sa + (p * STAGES + stage) * 2048;

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = wm + i * 16 + lane % 16, c = (lane / 16) * 8;
            uint32_t addr = __cvta_generic_to_shared(ap + r * 16 + (c ^ ((r & 4) << 1)));
            LDMATRIX_X4(ra[i][0], ra[i][1], ra[i][2], ra[i][3], addr);
        }
    };
    auto read_b = [&](int stage, int p) {
        auto &rb = RB[p];
        const half *bp = sb + (p * STAGES + stage) * 16 * LDB;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t addr = __cvta_generic_to_shared(bp + (lane % 16) * LDB + wn + j * 8);
            LDMATRIX_X2_T(rb[j][0], rb[j][1], addr);
        }
    };
    auto issue = [&](int p) {
        auto &ra = RA[p];
        auto &rb = RB[p];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int col_id = 0; col_id < 4; ++col_id) {
                int j = (i % 2) ? 3 - col_id : col_id;
                HMMA16816(acc[i][j][0], acc[i][j][1], ra[i][0], ra[i][1], ra[i][2], ra[i][3], rb[j][0], rb[j][1], acc[i][j][0], acc[i][j][1]);
            }
        }
    };
    auto compute_tile = [&](int stage) {
        read_a(stage, 1);
        read_b(stage, 1);
        issue(0);
        issue(1);
    };
    // One group per K=32 tile. A CTA barrier also protects stage reuse.
    const int tiles = K / 32;
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) load_tile(i * 32, i);
    CP_ASYNC_WAIT_GROUP(STAGES - 2);
    __syncthreads();
    read_a(0, 0);
    read_b(0, 0);
    for (int i = STAGES - 1; i < tiles; ++i) {
        load_tile(i * 32, i % STAGES);
        compute_tile((i + 1) % STAGES);
        CP_ASYNC_WAIT_GROUP(STAGES - 2);
        __syncthreads();
        read_a((i + 2) % STAGES, 0);
        read_b((i + 2) % STAGES, 0);
    }
    if constexpr (STAGES > 2) {
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        compute_tile((tiles - STAGES + 1 + i) % STAGES);
        if (i + 1 < STAGES - 1) {
            read_a((tiles - STAGES + 2 + i) % STAGES, 0);
            read_b((tiles - STAGES + 2 + i) % STAGES, 0);
        }
    }
    auto &packed = RA;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                packed[h][j][0] = acc[i][j][h];
#pragma unroll
                for (int x = 1; x < 4; ++x) packed[h][j][x] = __shfl_sync(0xffffffff, acc[i][j][h], lane + x);
            }
        }
        if (lane % 4 == 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    half *dst = C + (row + m + 16 * i + 8 * h) * N + col + wn + j * 8;
                    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<uint4 *>(packed[h][j]);
                }
            }
        }
    }
}

constexpr int Stages = 3, BM = 128, BN = 128, TileK = 32;
constexpr bool BlockSwizzle = true;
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
