// SPDX-License-Identifier: GPL-3.0-only
// grid_312 | wgmma_panel | persistent-scheduling | 常驻 312 个 CTA 轮流领取输出块
// 思路来源: LeetCUDA 8cf84d6, SM90a FP16, WGMMA SS using native row-major inputs.
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a grid_312.cu -lcublas -o bench && ./bench

#include "../benchmark.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;\n" ::)
#define CP_ASYNC_WAIT_GROUP(n) asm volatile("cp.async.wait_group %0;\n" ::"n"(n))
#define CP_ASYNC_CA(dst, src, bytes) asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(bytes))
#define WGMMA_FENCE() asm volatile("wgmma.fence.sync.aligned;" ::: "memory")
#define WGMMA_COMMIT_GROUP() asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory")
#define WGMMA_WAIT_GROUP(n) asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(n) : "memory")
#define WGMMA_REG_FENCE(x) asm volatile("" : "+r"(x) :: "memory")
// SS operands. A is K-major, B is N-major. Each thread accumulates 32 half2 values.
#define WGMMA_M64N128K16_F16F16F16(d, da, db) \
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %34, 0; " \
                 "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 " \
                 "{ %0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15," \
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}," \
                 " %32, %33, p, 1, 1, 0, 1; }" \
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), \
                   "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), \
                   "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), \
                   "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), \
                   "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), \
                   "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), \
                   "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), \
                   "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]) \
                 : "l"(da), "l"(db), "r"(1))

// 默认 M=4096, N=8192, K=8192. 输入 A[M,K], B[K,N], 输出 C[M,N], 均为行主序 FP16.
// grid(312,1,1), block(256,1,1) = 8 warps, 每 CTA 处理 128x128x32.
// threadIdx.x / 128 选 warpgroup. 两组沿 M 各算 64x128, 每 warp 写 16x128, 每线程累加 64 个 FP16 值.
// 常驻 CTA 按 gridDim.x 步长领取完整块.
// dim3 grid(312);
// gemm_fp16_grid_312<<<grid, 256, Smem>>>(a, b, c, M, N, K);
__global__ void __launch_bounds__(256) gemm_fp16_grid_312(const half *__restrict__ A, const half *__restrict__ B, half *__restrict__ C, int M, int N, int K) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    // A resident CTA visits tiles separated by the grid size.
    for (int tile = blockIdx.x; tile < (M / 128) * (N / 128); tile += gridDim.x) {
        const int row = tile / (N / 128) * 128, col = tile % (N / 128) * 128;
        constexpr int STAGES = 2;
        // Two K=16 panels inside one K=32 stage.
        extern __shared__ half smem[];
        half *sa = smem, *sb = smem + STAGES * 4096;
        // B is stored as 16x64 panels with a 128-byte swizzle.
        auto offset_b = [](int k, int n) {
            return (n / 64) * 1024 + k * 64 + ((n % 64) ^ ((k % 8) * 8));
        };
        auto load_tile = [&](int k, int stage) {
            // K32 分两片. 每个线程在两片内使用同一组相对坐标, A/B 各搬 8 个 FP16/片.
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                constexpr int elems = 128 * 16 / 256;
                const int st_smem_A_r = tid / (16 / elems);
                const int ld_gmem_A_c = tid % (16 / elems) * elems;
                const int st_smem_B_r = tid / (128 / elems);
                const int st_smem_B_c = tid % (128 / elems) * elems;
                const int st_smem_A_c = ld_gmem_A_c ^ ((st_smem_A_r & 4) << 1);
                half *st_smem_A = sa + (p * STAGES + stage) * 2048 + st_smem_A_r * 16 + st_smem_A_c;
                half *st_smem_B = sb + (p * STAGES + stage) * 2048 + offset_b(st_smem_B_r, st_smem_B_c);
                const int ld_gmem_A_r = row + st_smem_A_r;
                const half *ld_gmem_A = A + ld_gmem_A_r * K + k + p * 16 + ld_gmem_A_c;
                const int ld_gmem_B_r = k + p * 16 + st_smem_B_r;
                const int ld_gmem_B_c = st_smem_B_c;
                const half *ld_gmem_B = B + ld_gmem_B_r * N + col + ld_gmem_B_c;
                CP_ASYNC_CA(uint32_t(__cvta_generic_to_shared(st_smem_A)), ld_gmem_A, 16);
                CP_ASYNC_CA(uint32_t(__cvta_generic_to_shared(st_smem_B)), ld_gmem_B, 16);
            }
            CP_ASYNC_COMMIT_GROUP();
        };
        constexpr int elems_C = 64;  // 每线程 32 个打包的 FP16 对
        uint32_t acc[elems_C / 2] = {};
        auto compute_tile = [&](int stage) {
#pragma unroll
            for (int reg_C = 0; reg_C < elems_C / 2; ++reg_C) WGMMA_REG_FENCE(acc[reg_C]);
            WGMMA_FENCE();
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                // 128 个线程共享一组描述符, 硬件从共享内存读取整个 A/B 面板.
                const int off = (p * STAGES + stage) * 2048;
                const int ld_smem_A_r = (warp / 4) * 64;
                constexpr int ld_smem_A_c = 0;
                const unsigned ld_smem_A = __cvta_generic_to_shared(sa + off + ld_smem_A_r * 16 + ld_smem_A_c);
                constexpr int ld_smem_B_r = 0, ld_smem_B_c = 0;
                const unsigned ld_smem_B = __cvta_generic_to_shared(sb + off + offset_b(ld_smem_B_r, ld_smem_B_c));
                // 描述符步长以 16 B 为单位, A 沿用 XOR 布局.
                const uint64_t desc_A = (3ull << 62) | (16ull << 32) | (ld_smem_A >> 4);
                const uint64_t desc_B = (1ull << 62) | (64ull << 32) | (128ull << 16) | (ld_smem_B >> 4);
                WGMMA_M64N128K16_F16F16F16(acc, desc_A, desc_B);
            }
            WGMMA_COMMIT_GROUP();
            WGMMA_WAIT_GROUP(0);
#pragma unroll
            for (int reg_C = 0; reg_C < elems_C / 2; ++reg_C) WGMMA_REG_FENCE(acc[reg_C]);
        };
        // One group per K=32 tile. A CTA barrier also protects stage reuse.
        const int tiles = K / 32;
#pragma unroll
        for (int i = 0; i < STAGES - 1; ++i) load_tile(i * 32, i);
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
        for (int i = STAGES - 1; i < tiles; ++i) {
            load_tile(i * 32, i % STAGES);
            compute_tile((i + 1) % STAGES);
            CP_ASYNC_WAIT_GROUP(0);
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < STAGES - 1; ++i) {
            compute_tile((tiles - STAGES + 1 + i) % STAGES);
        }
        // 每个 8 列片段写两对 FP16, 行距为 8. 列偏移相对当前片段.
#pragma unroll
        for (int ld_reg_C_c = 0; ld_reg_C_c < elems_C / 4; ++ld_reg_C_c) {
            const int st_gmem_C_r = row + warp * 16 + lane / 4;
            const int st_gmem_C_c = lane % 4 * 2;
            const int st_gmem_C = st_gmem_C_r * N + col + ld_reg_C_c * 8 + st_gmem_C_c;
            *reinterpret_cast<uint32_t *>(C + st_gmem_C) = acc[ld_reg_C_c * 2];
            *reinterpret_cast<uint32_t *>(C + st_gmem_C + 8 * N) = acc[ld_reg_C_c * 2 + 1];
        }
        __syncthreads();
    }
}

constexpr int Stages = 2, BM = 128, BN = 128, TileK = 32;
constexpr bool BlockSwizzle = false;
constexpr int BPad = 0;
constexpr int Smem = Stages * TileK * (BM + BN + BPad) * sizeof(half);
constexpr int Stripe = BlockSwizzle ? 2048 : N;
static_assert(M % BM == 0 && N % Stripe == 0 && Stripe % BN == 0 && K % TileK == 0 && K / TileK >= Stages - 1);

int main(int argc, char **argv) {
    if (Smem > 49152) configure_smem(gemm_fp16_grid_312, Smem);
    return benchmark(argc, argv, [](auto a, auto b, auto c) {
        dim3 grid(312);
        gemm_fp16_grid_312<<<grid, 256, Smem>>>(a, b, c, M, N, K);
    }, Stages, Smem);
}
