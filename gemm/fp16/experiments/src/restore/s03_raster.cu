// SPDX-License-Identifier: GPL-3.0-only
// s03_raster | mainline=- | baseline=s02_stream | direction=block-swizzle | change=M 方向分组改为 8
// 思路来源: Humming 2c3631b (Apache-2.0), extracted dense specialization. Driver adapted from SM80 (GPL-3.0).
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a s03_raster.cu -lcublas -o bench && ./bench
// Dense FP16 specialization. K32 stages, 16-byte vector copies.
#include "../../../benchmark.hpp"
#include "../../../packed.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

constexpr int BM = 128, BN = 128, WN = 32, Grid = 156;
constexpr int Stages = 3, Threads = 256, MathThreads = 256;
constexpr int ConsumerUnroll = 3;
constexpr int StageBytes = (BM + BN) * 32 * sizeof(half);
constexpr int OutputBytes = BM * BN * sizeof(half);
constexpr int OutputOffset = 1024;
constexpr int Smem = 1024 + Stages * StageBytes;
static_assert(OutputOffset + OutputBytes <= Smem);
static_assert(Stages >= 3 && (BN / WN) % 4 == 0, "WGMMA needs four cooperating warps and a free input stage");

#define CP_ASYNC_CG(dst, src) \
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory")
#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;" ::: "memory")
#define CP_ASYNC_WAIT_GROUP(n) asm volatile("cp.async.wait_group %0;" :: "n"(n) : "memory")
#define WGMMA_FENCE() asm volatile("wgmma.fence.sync.aligned;" ::: "memory")
#define WGMMA_COMMIT_GROUP() asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory")
#define WGMMA_WAIT_GROUP(n) asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(n) : "memory")
#define WGMMA_REG_FENCE(x) asm volatile("" : "+r"(x) :: "memory")
// Compute C^T = B^T A^T. One warpgroup shares both descriptors.
#define WGMMA_M64N64K16_F16F16F16(d, db, da) \
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %18, 0; " \
                 "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 " \
                 "{ %0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0; }" \
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), \
                   "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), \
                   "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), \
                   "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]) \
                 : "l"(db), "l"(da), "r"(1))
#define LD_ACQUIRE_GPU(value, ptr) \
    asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(value) : "l"(ptr) : "memory")
#define FENCE_GPU() asm volatile("fence.acq_rel.gpu;" ::: "memory")
#define BAR_SYNC(id, count) asm volatile("bar.sync %0, %1;" :: "r"(id), "n"(count) : "memory")

// Complete waves use whole tiles. Split the tail into contiguous K32 intervals.
// Number slices from high K to low K so the last interval initializes C.
struct Scheduler {
    static constexpr unsigned Blocks = (4096 / BM) * (8192 / BN);
    static constexpr unsigned Full = Blocks / Grid * Grid;
    static constexpr unsigned Step = ((Blocks - Full) * 256 + Grid - 1) / Grid;
    unsigned whole = blockIdx.x, cursor = blockIdx.x * Step;
    unsigned end = min(cursor + Step, (Blocks - Full) * 256);
    unsigned tile, first = 0, count = 256, rank = 0, parts = 1;

    __device__ __forceinline__ bool next() {
        if (whole < Full) {
            tile = whole;
            whole += Grid;
            return true;
        }
        if (cursor >= end) return false;
        unsigned offset = cursor / 256;
        tile = Full + offset;
        first = cursor % 256;
        count = min(256 - first, end - cursor);
        unsigned last = (offset * 256 + 255) / Step;
        rank = last - cursor / Step;
        parts = last - offset * 256 / Step + 1;
        cursor += count;
        return true;
    }
};
// A uses a 64-byte swizzle. B uses a K8 slab stride of BN vectors.
struct Accumulator {
    uint32_t reg[WN / 16][16] = {};

    __device__ __forceinline__ void fence() {
#pragma unroll
        for (int j = 0; j < WN / 16; ++j)
#pragma unroll
            for (int r = 0; r < 16; ++r) WGMMA_REG_FENCE(reg[j][r]);
    }

    __device__ __forceinline__ void issue(unsigned stage, unsigned k16, unsigned warp) {
        unsigned a = stage + (warp / (BN / WN)) * 64 * 64;
        uint64_t da = (2ull << 62) | (32ull << 32) | ((a >> 4) + k16 * 2);
        fence();
        WGMMA_FENCE();
#pragma unroll
        for (int j = 0; j < WN / 16; ++j) {
            unsigned row = (warp % (BN / WN)) / 4 * (WN * 4) + j * 64;
            unsigned b = stage + BM * 64 + (k16 * 2 * BN + row) * 16;
            uint64_t db = (8ull << 32) | (uint64_t(BN) << 16) | (b >> 4);
            WGMMA_M64N64K16_F16F16F16(reg[j], db, da);
        }
        WGMMA_COMMIT_GROUP();
    }

    __device__ __forceinline__ void wait() {
        WGMMA_WAIT_GROUP(0);
        fence();
    }
};

// 默认 M=4096, N=8192, K=8192. 输入 A[M,K], B[K,N], 输出 C[M,N], 均为行主序 FP16.
// 计时前预排 B 为 packed[K/8,N,8] FP16. scale[N] 为 FP16 单位列系数, locks[65536] 为 int32 分片计数器.
// block(256,1,1) = 8 warps, 每 CTA 128x128x32, grid(156,1,1). 末轮按 K 分片归约.
// threadIdx.x 0..255 为 2 个计算 warpgroup, 每组 4 warps 算 64x128, 每线程 64 个 FP16 累加值.
// gemm_fp16_s03_raster<<<Grid, Threads, Smem>>>(a, ws.packed, c, ws.scale, ws.locks);
__global__ __launch_bounds__(Threads, 2)
void gemm_fp16_s03_raster(const half *A, const half *B, half *C, const half *scale, int *locks) {
    extern __shared__ int4 smem[];
    unsigned base = __cvta_generic_to_shared(smem);
    unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    auto stage_addr = [&](unsigned s) { return base + 1024 + s * StageBytes; };
    Scheduler scheduler;
    while (scheduler.next()) {
        unsigned tile = scheduler.tile, first = scheduler.first, iters = scheduler.count;
        constexpr unsigned GroupM = 8, GroupTiles = GroupM * (8192 / BN);
        unsigned start = tile / GroupTiles * GroupM;
        unsigned height = min(GroupM, 4096u / BM - start);
        unsigned row0 = (start + tile % GroupTiles % height) * BM;
        unsigned col0 = tile % GroupTiles / height * BN;
        unsigned k0 = first * 4;
        const int4 *b_ptr = reinterpret_cast<const int4 *>(B) + k0 * 8192 + col0;
        Accumulator mma;
        __syncthreads();

        // Copy A in 16-byte vectors and B in groups of 64 columns x K32.
        auto load_stage = [&](unsigned stage, bool valid) {
            if (valid) {
                unsigned dst = stage_addr(stage);
#pragma unroll
                for (unsigned i = 0; i < BM * 4 / Threads; ++i) {
                    unsigned v = tid + i * Threads;
                    unsigned row = v / 4, vec = v % 4;
                    unsigned addr = dst + (v ^ (row / 2 % 4)) * 16;
                    CP_ASYNC_CG(addr, reinterpret_cast<const int4 *>(A) + (row0 + row) * 1024 + k0 + vec);
                }
#pragma unroll
                for (unsigned i = 0; i < BN * 4 / Threads; ++i) {
                    unsigned index = i * Threads + tid;
                    unsigned n = index / 256 * 64 + index % 64, slab = index % 256 / 64;
                    unsigned local = n % (4 * WN);
                    unsigned mapped = n - local + local % WN / 16 * 64 + local / WN * 16 + local % 16;
                    unsigned addr = dst + BM * 64 + (slab * BN + mapped) * 16;
                    CP_ASYNC_CG(addr, b_ptr + slab * 8192 + n);
                }
                b_ptr += 4 * 8192;
                k0 += 4;
            }
            CP_ASYNC_COMMIT_GROUP();
        };
        load_stage(0, true);
        if constexpr (Stages > 2) load_stage(1, iters > 1);
        CP_ASYNC_WAIT_GROUP(Stages - 2);
        __syncthreads();

        // Issue the next copy between the two K16 operations of this stage.
        auto consume_stage = [&](unsigned stage, unsigned remaining) {
            if (remaining == 1) {
                if (tid < BN / 8)
                    CP_ASYNC_CG(base + tid * 16, reinterpret_cast<const int4 *>(scale + col0) + tid);
                CP_ASYNC_COMMIT_GROUP();
            }
#pragma unroll
            for (unsigned k16 = 0; k16 < 2; ++k16) {
                if (k16 == 1 && remaining > 1) {
                    CP_ASYNC_WAIT_GROUP(Stages - 2);
                    __syncthreads();
                }
                mma.issue(stage_addr(stage), k16, warp);
                mma.wait();
                if (k16 == 0) {
                    __syncthreads();
                    load_stage((stage + Stages - 1) % Stages, remaining >= Stages);
                }
            }
        };
#pragma unroll 1
        for (unsigned cycle = 0; cycle < iters / Stages; ++cycle) {
#pragma unroll ConsumerUnroll
            for (unsigned stage = 0; stage < Stages; ++stage)
                consume_stage(stage, iters - cycle * Stages - stage);
        }
#pragma unroll ConsumerUnroll
        for (unsigned stage = 0; stage < Stages; ++stage)
            if (stage < iters % Stages) consume_stage(stage, iters % Stages - stage);

        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
        // The first KiB holds per-column scales. Pack C as 64-column panels.
        auto *weights = reinterpret_cast<half2 *>(smem);
        auto *out = reinterpret_cast<half2 *>(smem + OutputOffset / 16);
        unsigned wg = tid / 128;
        auto sync_output = [&] { BAR_SYNC(wg + 1, 128); };
        int *lock = locks + (scheduler.parts > 1 ? tile - Scheduler::Full : 0) * 2 + wg;
        if (scheduler.parts > 1) {
            if (tid % 128 == 0) {
                int state;
                do { LD_ACQUIRE_GPU(state, lock); } while (state > (scheduler.rank ? -1 : 0));
            }
            sync_output();
        }
#pragma unroll
        for (unsigned j = 0; j < WN / 16; ++j) {
#pragma unroll
            for (unsigned pair = 0; pair < 2; ++pair) {
                unsigned nw = warp % (BN / WN);
                unsigned col = nw * WN / 8 + j * 2 + pair;
                half2 factor = weights[col * 4 + lane / 8];
#pragma unroll
                for (unsigned i = 0; i < 8; ++i) {
                    unsigned bits = mma.reg[j][i * 2 + pair];
                    unsigned other = __shfl_xor_sync(0xffffffff, bits, 4);
                    unsigned packed = (lane & 4) ? __byte_perm(other, bits, 0x7632)
                                                  : __byte_perm(bits, other, 0x5410);
                    unsigned row = warp / (BN / WN) * 64 + i * 8 + lane % 4 * 2 + lane / 4 % 2;
                    unsigned v = (col / 8 * BM + row) * 8 + (col % 8 ^ row % 8);
                    out[v * 4 + lane / 8] = __hmul2(*reinterpret_cast<half2 *>(&packed), factor);
                }
            }
        }
        sync_output();
#pragma unroll
        for (unsigned i = 0; i < BM * BN / (MathThreads * 8); ++i) {
            unsigned idx = i * 128 + tid % 128;
            unsigned row = wg / (BN / (4 * WN)) * 64 + idx / 8 % 64;
            unsigned col = wg % (BN / (4 * WN)) * (4 * WN / 8) + idx / (8 * 64) * 8 + idx % 8;
            unsigned v = (col / 8 * BM + row) * 8 + (col % 8 ^ row % 8);
            int4 val = reinterpret_cast<int4 *>(out)[v];
            auto *dest = reinterpret_cast<int4 *>(C) + (row0 + row) * 1024 + col0 / 8 + col;
            if (scheduler.rank == 0) *dest = val;
            else {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    atomicAdd(reinterpret_cast<half2 *>(dest) + j, reinterpret_cast<half2 *>(&val)[j]);
            }
        }
        sync_output();
        if (scheduler.parts > 1 && tid % 128 == 0) {
            FENCE_GPU();
            if (scheduler.rank == 0) __stcg(lock, 1 - int(scheduler.parts));
            else atomicAdd(lock, 1);
        }
    }
}

int main(int argc, char **argv) {
    PackedWorkspace<BLayout::K8, BM, BN, WN> ws{};
    configure_smem(gemm_fp16_s03_raster, Smem);
    return benchmark(argc, argv, [&ws](auto a, auto b, auto c) {
        gemm_fp16_s03_raster<<<Grid, Threads, Smem>>>(a, ws.packed, c, ws.scale, ws.locks);
    }, Stages, Smem, ws);
}
