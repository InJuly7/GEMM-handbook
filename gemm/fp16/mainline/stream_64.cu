// SPDX-License-Identifier: GPL-3.0-only
// stream_64 | grid_312 | work-partition+register-budget | 切分尾波并按每 SM 四个 CTA 限制寄存器
// 思路来源: LeetCUDA 8cf84d6, SM90a FP16, WGMMA SS using native row-major inputs.
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a stream_64.cu -lcublas -o bench && ./bench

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

// Divide the tail evenly in K32 units. A CTA can touch two output tiles.
// No spinning: the last arriving slice reduces the saved half2 partials.
constexpr int Grid = 312, Full = Grid * 6;
constexpr int Tail = 2048 - Full, Step = (Tail * 256 + Grid - 1) / Grid;
constexpr int Slots = (256 + Step - 2) / Step + 1;
static_assert(Step <= 256 && Slots <= 3);
#define ARRIVE_LAST(old, ptr) \
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(ptr) : "memory")

// 默认 M=4096, N=8192, K=8192. 输入 A[M,K], B[K,N], 输出 C[M,N], 均为行主序 FP16.
// 工作区 partials[176,3,8192] 为 uint32 打包 half2, counts[176] 为 uint32 到达计数.
// grid(312,1,1), block(256,1,1) = 8 warps, 每 CTA 处理 128x128x32.
// threadIdx.x / 128 选 warpgroup. 两组沿 M 各算 64x128, 每 warp 写 16x128, 每线程累加 64 个 FP16 值.
// 前 6 轮整块, 尾部 176 块按 K 分片, 末到 CTA 归约.
// dim3 grid(Grid);
// gemm_fp16_stream_64<<<grid, 256, Smem>>>(a, b, c, M, N, K, ws.partials, ws.counts);
__global__ void __launch_bounds__(256, 4) gemm_fp16_stream_64(const half *__restrict__ A, const half *__restrict__ B, half *__restrict__ C, int M, int N, int K, uint32_t *partials, unsigned *counts) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    unsigned last = 0;
    int cursor = blockIdx.x * Step;
    const int end = min(cursor + Step, Tail * 256);
    for (int round = 0; round < Full / Grid || cursor < end; ++round) {
        const bool split = round >= Full / Grid;
        const int tile = split ? Full + cursor / 256 : blockIdx.x + round * Grid;
        const int first = split ? cursor % 256 : 0;
        const int count = split ? min(256 - first, end - cursor) : 256;
        const int row = tile / (N / 128) * 128, col = tile % (N / 128) * 128;
        // Two warpgroups split M into 64-row halves. A warp stores 16 full rows.
        const int group = warp / 4;
        constexpr int STAGES = 2;
        // Two K=16 panels inside one K=32 stage.
        extern __shared__ half smem[];
        half *sa = smem, *sb = smem + STAGES * 4096;
        // B is stored as 16x64 panels with a 128-byte swizzle.
        auto offset_b = [](int k, int n) {
            return (n / 64) * 1024 + k * 64 + ((n % 64) ^ ((k % 8) * 8));
        };
        auto load_tile = [&](int k, int stage) {
            const int ar = tid / 2, ak = tid % 2 * 8;
            const int bk = tid / 16, bn = tid % 16 * 8;
            const int physical = ak ^ ((ar & 4) << 1);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                half *ad = sa + (p * STAGES + stage) * 2048 + ar * 16 + physical;
                half *bd = sb + (p * STAGES + stage) * 2048 + offset_b(bk, bn);
                const half *as = A + (row + ar) * K + k + p * 16 + ak;
                const half *bs = B + (k + p * 16 + bk) * N + col + bn;
                CP_ASYNC_CA(uint32_t(__cvta_generic_to_shared(ad)), as, 16);
                CP_ASYNC_CA(uint32_t(__cvta_generic_to_shared(bd)), bs, 16);
            }
            CP_ASYNC_COMMIT_GROUP();
        };
        uint32_t acc[32] = {};
        auto compute_tile = [&](int stage) {
#pragma unroll
            for (int i = 0; i < 32; ++i) WGMMA_REG_FENCE(acc[i]);
            WGMMA_FENCE();
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                int off = (p * STAGES + stage) * 2048;
                unsigned a = __cvta_generic_to_shared(sa + off + group * 64 * 16);
                unsigned b = __cvta_generic_to_shared(sb + off);
                // Descriptor strides are in 16-byte units. A keeps the original XOR.
                uint64_t da = (3ull << 62) | (16ull << 32) | (a >> 4);
                uint64_t db = (1ull << 62) | (64ull << 32) | (128ull << 16) | (b >> 4);
                WGMMA_M64N128K16_F16F16F16(acc, da, db);
            }
            WGMMA_COMMIT_GROUP();
            WGMMA_WAIT_GROUP(0);
#pragma unroll
            for (int i = 0; i < 32; ++i) WGMMA_REG_FENCE(acc[i]);
        };
        // One group per K=32 tile. A CTA barrier also protects stage reuse.
        const int tiles = count;
#pragma unroll
        for (int i = 0; i < STAGES - 1; ++i) load_tile((first + i) * 32, i);
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
        for (int i = STAGES - 1; i < tiles; ++i) {
            load_tile((first + i) * 32, i % STAGES);
            compute_tile((i + 1) % STAGES);
            CP_ASYNC_WAIT_GROUP(0);
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < STAGES - 1; ++i) {
            compute_tile((tiles - STAGES + 1 + i) % STAGES);
        }
        if (split) {
            int index = tile - Full;
            int start = index * 256 / Step;
            int rank = cursor / Step - start;
            unsigned parts = (index * 256 + 255) / Step - start + 1;
            cursor += count;
            uint32_t *dst = partials + index * Slots * 8192 + tid;
#pragma unroll
            for (int i = 0; i < 32; ++i) dst[rank * 8192 + i * 256] = acc[i];
            __syncthreads();
            if (tid == 0) {
                unsigned old;
                ARRIVE_LAST(old, counts + index);
                last = old + 1 == parts;
                if (last) counts[index] = 0;
            }
            __syncthreads();
            bool write = __syncthreads_or(tid == 0 && last);
            __syncthreads();
            if (!write) continue;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                half2 value = __hadd2(*reinterpret_cast<half2 *>(dst + i * 256),
                                      *reinterpret_cast<half2 *>(dst + 8192 + i * 256));
                if (parts == 3) value = __hadd2(value, *reinterpret_cast<half2 *>(dst + 16384 + i * 256));
                acc[i] = *reinterpret_cast<uint32_t *>(&value);
            }
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            int offset = (row + warp * 16 + lane / 4) * N + col + j * 8 + lane % 4 * 2;
            *reinterpret_cast<uint32_t *>(C + offset) = acc[j * 2];
            *reinterpret_cast<uint32_t *>(C + offset + 8 * N) = acc[j * 2 + 1];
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
    TailWorkspace<Tail, Slots> ws{};
    if (Smem > 49152) configure_smem(gemm_fp16_stream_64, Smem);
    return benchmark(argc, argv, [&ws](auto a, auto b, auto c) {
        dim3 grid(Grid);
        gemm_fp16_stream_64<<<grid, 256, Smem>>>(a, b, c, M, N, K, ws.partials, ws.counts);
    }, Stages, Smem, ws);
}
