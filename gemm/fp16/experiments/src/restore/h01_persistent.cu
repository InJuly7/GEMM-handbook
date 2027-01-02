// SPDX-License-Identifier: GPL-3.0-only
// h01_persistent | mainline=- | baseline=h00_mma | direction=persistent-scheduling | change=常驻 156 个 CTA 依次领取输出块
// 思路来源: Humming 2c3631b (Apache-2.0), extracted dense specialization. Driver adapted from SM80 (GPL-3.0).
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a h01_persistent.cu -lcublas -o bench && ./bench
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

#define CP_ASYNC_CG(dst, src) \
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory")
#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;" ::: "memory")
#define CP_ASYNC_WAIT_GROUP(n) asm volatile("cp.async.wait_group %0;" :: "n"(n) : "memory")
#define LDMATRIX_X4(a, addr) \
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 { %0,%1,%2,%3}, [%4];" \
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr))
#define LDMATRIX_X2(b, addr) \
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 { %0,%1}, [%2];" \
                 : "=r"(b[0]), "=r"(b[1]) : "r"(addr))
#define HMMA16816(d, a, b) \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 " \
                 "{ %0,%1}, { %2,%3,%4,%5}, { %6,%7}, { %0,%1};" \
                 : "+r"(d[0]), "+r"(d[1]) \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]))

struct Fragment {
    uint32_t a[4][4], b[WN / 8][2];

    __device__ __forceinline__ void load(unsigned stage, unsigned k16, unsigned warp, unsigned lane) {
#pragma unroll
        for (int j = 0; j < WN / 8; ++j) {
            unsigned row = warp % (BN / WN) * WN + j * 8 + lane % 8;
            unsigned slab = k16 * 2 + lane / 8 % 2;
            LDMATRIX_X2(b[j], stage + BM * 64 + (slab * BN + row) * 16);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned row = warp / (BN / WN) * 64 + i * 16 + lane % 16;
            unsigned vec = (k16 * 2 + lane / 16) ^ (row / 2 % 4);
            LDMATRIX_X4(a[i], stage + (row * 4 + vec) * 16);
        }
    }
};

struct Accumulator {
    uint32_t reg[4][WN / 8][2] = {};

    __device__ __forceinline__ void run(Fragment &frag) {
#pragma unroll
        for (int j = 0; j < WN / 8; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) HMMA16816(reg[i][j], frag.a[i], frag.b[j]);
    }
};

// 默认 M=4096, N=8192, K=8192. 输入 A[M,K], B[K,N], 输出 C[M,N], 均为行主序 FP16.
// 计时前预排 B 为 packed[K/8,N,8] FP16. scale[N] 为 FP16 单位列系数, locks[65536] 为 int32 备用工作区.
// block(256,1,1) = 8 warps, 每 CTA 128x128x32, grid(156,1,1). 常驻 CTA 轮流取完整块.
// threadIdx.x / 32 为 warp 编号. 按 MxN 排成 2x4, 每 warp 计算 64x32, 每线程 64 个 FP16 累加值.
// gemm_fp16_h01_persistent<<<Grid, Threads, Smem>>>(a, ws.packed, c, ws.scale, ws.locks);
__global__ __launch_bounds__(Threads, 2)
void gemm_fp16_h01_persistent(const half *A, const half *B, half *C, const half *scale, int *locks) {
    extern __shared__ int4 smem[];
    unsigned base = __cvta_generic_to_shared(smem);
    unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    auto stage_addr = [&](unsigned s) { return base + 1024 + s * StageBytes; };
    for (unsigned tile = blockIdx.x; tile < (4096 / BM) * (8192 / BN); tile += gridDim.x) {
        constexpr unsigned first = 0, iters = 256;
        unsigned row0 = tile / (8192 / BN) * BM, col0 = tile % (8192 / BN) * BN;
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
                    unsigned addr = dst + BM * 64 + (slab * BN + n) * 16;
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
        Fragment frag[2];
        frag[0].load(stage_addr(0), 0, warp, lane);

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
                unsigned next = k16 ? (stage + 1) % Stages : stage;
                frag[1 - k16].load(stage_addr(next), 1 - k16, warp, lane);
                mma.run(frag[k16]);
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
        auto sync_output = [&] { __syncthreads(); };
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
#pragma unroll
            for (unsigned j = 0; j < WN / 8; ++j) {
                unsigned col = warp % (BN / WN) * WN / 8 + j;
                half2 factor = weights[col * 4 + lane % 4];
#pragma unroll
                for (unsigned part = 0; part < 2; ++part) {
                    unsigned row = warp / (BN / WN) * 64 + i * 16 + part * 8 + lane / 4;
                    unsigned v = (col / 8 * BM + row) * 8 + (col % 8 ^ row % 8);
                    half2 value = *reinterpret_cast<half2 *>(&mma.reg[i][j][part]);
                    out[v * 4 + lane % 4] = __hmul2(value, factor);
                }
            }
        }
        sync_output();
#pragma unroll
        for (unsigned i = 0; i < BM * BN / (MathThreads * 8); ++i) {
            unsigned idx = i * MathThreads + tid;
            unsigned row = idx / 8 % BM;
            unsigned col = idx / (8 * BM) * 8 + idx % 8;
            unsigned v = (col / 8 * BM + row) * 8 + (col % 8 ^ row % 8);
            int4 val = reinterpret_cast<int4 *>(out)[v];
            auto *dest = reinterpret_cast<int4 *>(C) + (row0 + row) * 1024 + col0 / 8 + col;
            *dest = val;
        }
        sync_output();
    }
}

int main(int argc, char **argv) {
    PackedWorkspace<BLayout::K8, BM, BN, WN> ws{};
    configure_smem(gemm_fp16_h01_persistent, Smem);
    return benchmark(argc, argv, [&ws](auto a, auto b, auto c) {
        gemm_fp16_h01_persistent<<<Grid, Threads, Smem>>>(a, ws.packed, c, ws.scale, ws.locks);
    }, Stages, Smem, ws);
}
