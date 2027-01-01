// SPDX-License-Identifier: GPL-3.0-only
// h11a_atomic | mainline=- | baseline=h11_raster | direction=work-partition | change=尾波按 K 分工, 首段 TMA 写回, 其他分片用 half2 原子加
// 思路来源: Humming 2c3631b (Apache-2.0), extracted dense specialization. Driver adapted from SM80 (GPL-3.0).
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a h11a_atomic.cu -lcublas -lcuda -o bench && ./bench
// Standalone dense FP16 specialization. K32 stages, 16-byte vector copies.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

constexpr int BM = 64, BN = 256, WN = 64, Grid = 156;
constexpr int Stages = 3, Threads = 256, MathThreads = 128;
constexpr int ConsumerUnroll = 3;
constexpr int StageBytes = (BM + BN) * 32 * sizeof(half);
constexpr int OutputBytes = BM * BN * sizeof(half);
constexpr int OutputOffset = 1024;
constexpr int Smem = 1024 + Stages * StageBytes + 1024;
static_assert(OutputOffset + OutputBytes <= Smem);
static_assert(Stages >= 3 && (BN / WN) % 4 == 0, "WGMMA needs four cooperating warps and a free input stage");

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
#define MBARRIER_INIT(ptr, count) \
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(ptr), "r"(count) : "memory")
#define MBARRIER_WAIT(ptr, parity) \
    asm volatile("{ .reg .pred ready; WAIT: mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], %1; " \
                 "@!ready bra WAIT; }" :: "r"(ptr), "r"(parity) : "memory")
#define MBARRIER_EXPECT_TX(ptr, bytes) \
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(ptr), "r"(bytes) : "memory")
#define FENCE_ASYNC() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define TMA_LOAD_2D(dst, map, k, row, bar) \
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes " \
                 "[%0], [%1, { %2, %3}], [%4];" :: "r"(dst), "l"(map), "r"(k), "r"(row), "r"(bar) : "memory")
#define TMA_PREFETCH_2D(map, k, row) \
    asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global [%0, { %1, %2}];" :: "l"(map), "r"(k), "r"(row) : "memory")
#define TMA_LOAD_5D(dst, map, col, k, bar) \
    asm volatile("cp.async.bulk.tensor.5d.shared::cta.global.mbarrier::complete_tx::bytes " \
                 "[%0], [%1, {0, %2, 0, %3, 0}], [%4];" :: "r"(dst), "l"(map), "r"(col), "r"(k), "r"(bar) : "memory")
#define TMA_LOAD_4D(dst, map, col, bar) \
    asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes " \
                 "[%0], [%1, {0, %2, 0, 0}], [%3];" :: "r"(dst), "l"(map), "r"(col), "r"(bar) : "memory")
#define TMA_PREFETCH_4D(map, col) \
    asm volatile("cp.async.bulk.prefetch.tensor.4d.L2.global [%0, {0, %1, 0, 0}];" :: "l"(map), "r"(col) : "memory")
#define TMA_STORE_3D(map, row, col, src) \
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {0, %1, %2}], [%3];" \
                 :: "l"(map), "r"(row), "r"(col), "r"(src) : "memory")
#define CP_ASYNC_BULK_COMMIT_GROUP() asm volatile("cp.async.bulk.commit_group;" ::: "memory")
#define CP_ASYNC_BULK_WAIT_GROUP(n) asm volatile("cp.async.bulk.wait_group %0;" :: "n"(n) : "memory")
#define SETMAXNREG_DEC(n) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(n))
#define SETMAXNREG_INC(n) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(n))
#define MBARRIER_ARRIVE(ptr) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(ptr) : "memory")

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

// Each stage has a ready barrier. The scale transfer has its own barrier.
__global__ __launch_bounds__(Threads, 2)
void gemm_fp16_h11a_atomic(const __grid_constant__ CUtensorMap mapA,
             const __grid_constant__ CUtensorMap mapB,
             const __grid_constant__ CUtensorMap mapC,
             half *C,
             const __grid_constant__ CUtensorMap mapS,
             int *locks) {
    extern __shared__ int4 smem[];
    unsigned base = __cvta_generic_to_shared(smem);
    unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    auto stage_addr = [&](unsigned s) { return base + 1024 + s * StageBytes; };
    auto ready = [&](unsigned s) { return base + Smem - 1024 + 8 * s; };
    unsigned channel = ready(Stages);
    // The second warpgroup fills the ring. Each consumer releases its slot.
    auto empty = [&](unsigned s) { return ready(Stages + 1 + s); };
    // Keep register live ranges disjoint until both warpgroups have finished.
    if (tid >= MathThreads) {
        SETMAXNREG_DEC(24);
        Scheduler scheduler;
        while (scheduler.next()) {
            unsigned tile = scheduler.tile, first = scheduler.first, iters = scheduler.count;
            constexpr unsigned GroupM = 36, GroupTiles = GroupM * (8192 / BN);
            unsigned start = tile / GroupTiles * GroupM;
            unsigned height = min(GroupM, 4096u / BM - start);
            unsigned row0 = (start + tile % GroupTiles % height) * BM;
            unsigned col0 = tile % GroupTiles / height * BN;
            unsigned k0 = first * 4;
            if (tid == 128) {
#pragma unroll
                for (unsigned s = 0; s < Stages; ++s) {
                    MBARRIER_INIT(ready(s), 1u);
                    MBARRIER_INIT(empty(s), 128u);
                }
                MBARRIER_INIT(channel, 1u);
                FENCE_ASYNC();
                TMA_PREFETCH_2D(&mapA, k0 * 8, row0);
                TMA_PREFETCH_4D(&mapS, col0 / 16);
            }
            BAR_SYNC(0u, Threads);

            auto load_channel = [&] {
                MBARRIER_EXPECT_TX(channel, BN * 2);
                TMA_LOAD_4D(base, &mapS, col0 / 16, channel);
            };
            auto load_stage = [&](unsigned stage) {
                unsigned dst = stage_addr(stage), bar = ready(stage);
                MBARRIER_EXPECT_TX(bar, StageBytes);
                TMA_LOAD_2D(dst, &mapA, k0 * 8, row0, bar);
                TMA_LOAD_5D(dst + BM * 64, &mapB, col0 / WN, k0, bar);
                k0 += 4;
            };

            if (tid == MathThreads) {
                auto produce_stage = [&](unsigned step, unsigned stage) {
                    if (step >= Stages) MBARRIER_WAIT(empty(stage), (step / Stages - 1) & 1);
                    if (step == iters - 1) load_channel();
                    load_stage(stage);
                };
#pragma unroll 1
                for (unsigned cycle = 0; cycle < iters / Stages; ++cycle) {
#pragma unroll 3
                    for (unsigned s = 0; s < Stages; ++s) produce_stage(cycle * Stages + s, s);
                }
#pragma unroll 3
                for (unsigned s = 0; s < Stages; ++s)
                    if (s < iters % Stages) produce_stage(iters - iters % Stages + s, s);
            }
            BAR_SYNC(0u, Threads);
        }
    } else {
        SETMAXNREG_INC(232);
        Scheduler scheduler;
        while (scheduler.next()) {
            unsigned tile = scheduler.tile, iters = scheduler.count;
            constexpr unsigned GroupM = 36, GroupTiles = GroupM * (8192 / BN);
            unsigned start = tile / GroupTiles * GroupM;
            unsigned height = min(GroupM, 4096u / BM - start);
            unsigned row0 = (start + tile % GroupTiles % height) * BM;
            unsigned col0 = tile % GroupTiles / height * BN;
            BAR_SYNC(0u, Threads);
            Accumulator mma;
            MBARRIER_WAIT(ready(0), 0u);
            auto consume_stage = [&](unsigned step, unsigned stage) {
                mma.issue(stage_addr(stage), 0, warp);
                mma.wait();
                if (step + 1 < iters) MBARRIER_WAIT(ready((stage + 1) % Stages), ((step + 1) / Stages) & 1);
                mma.issue(stage_addr(stage), 1, warp);
                mma.wait();
                MBARRIER_ARRIVE(empty(stage));
            };
#pragma unroll 1
            for (unsigned cycle = 0; cycle < iters / Stages; ++cycle) {
#pragma unroll ConsumerUnroll
                for (unsigned s = 0; s < Stages; ++s) consume_stage(cycle * Stages + s, s);
            }
#pragma unroll ConsumerUnroll
            for (unsigned s = 0; s < Stages; ++s)
                if (s < iters % Stages) consume_stage(iters - iters % Stages + s, s);
            MBARRIER_WAIT(channel, 0u);
            BAR_SYNC(1u, 128);
            // The first KiB holds per-column scales. Pack C as 64-column panels.
            auto *weights = reinterpret_cast<half2 *>(smem);
            auto *out = reinterpret_cast<half2 *>(smem + OutputOffset / 16);
            auto sync_output = [&] { BAR_SYNC(1u, 128); };
            int *lock = locks + (scheduler.parts > 1 ? tile - Scheduler::Full : 0);
            if (scheduler.parts > 1) {
                if (tid == 0) {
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
            FENCE_ASYNC();
            sync_output();
            if (scheduler.rank != 0) {
#pragma unroll
                for (unsigned i = 0; i < BM * BN / (MathThreads * 8); ++i) {
                    unsigned idx = i * MathThreads + tid;
                    unsigned row = idx / 8 % BM, col = idx / (8 * BM) * 8 + idx % 8;
                    unsigned v = (col / 8 * BM + row) * 8 + (col % 8 ^ row % 8);
                    auto *dest = reinterpret_cast<half2 *>(C + (row0 + row) * 8192 + col0 + col * 8);
#pragma unroll
                    for (int j = 0; j < 4; ++j) atomicAdd(dest + j, out[v * 4 + j]);
                }
            } else if (tid == 0) {
                TMA_STORE_3D(&mapC, row0, col0 / 64, base + OutputOffset);
                CP_ASYNC_BULK_COMMIT_GROUP();
                CP_ASYNC_BULK_WAIT_GROUP(0);
            }
            sync_output();
            if (scheduler.parts > 1 && tid == 0) {
                FENCE_GPU();
                if (scheduler.rank == 0) __stcg(lock, 1 - int(scheduler.parts));
                else atomicAdd(lock, 1);
            }
            // Output aliases the ring. Release it only after TMA completion.
            BAR_SYNC(0u, Threads);
        }
    }

}
namespace {
void check(cublasStatus_t status, int line) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS line %d: status %d\n", line, int(status));
        exit(EXIT_FAILURE);
    }
}
#define CHECK(call) check((call), __LINE__)

}  // namespace

void reference_gemm(const half *a, const half *b, float *ref, int M, int N, int K) {
    cublasHandle_t handle;
    CHECK(cublasCreate(&handle));
    // cuBLAS column-major view: C^T = B^T A^T.
    const float alpha = 1, beta = 0;
    CHECK(cublasGemmEx(handle,
                       CUBLAS_OP_N,
                       CUBLAS_OP_N,
                       N,
                       M,
                       K,
                       &alpha,
                       b,
                       CUDA_R_16F,
                       N,
                       a,
                       CUDA_R_16F,
                       K,
                       &beta,
                       ref,
                       CUDA_R_32F,
                       N,
                       CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT));
    CHECK(cublasDestroy(handle));
}

#undef CHECK

void reference_gemm(const half *a, const half *b, float *ref, int M, int N, int K);

namespace {
constexpr int M = 4096, N = 8192, K = 8192;

void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA line %d: %s\n", line, cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}
#define CHECK(call) check((call), __LINE__)

half *packed, *scale;
int *locks;
CUtensorMap mapA, mapB, mapC, mapS;
__global__ void pack_b(const half *src, half *dst) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = i / N, n = i % N;
    dst[((k / 8) * N + n) * 8 + k % 8] = src[i];
}
CUtensorMap descriptor(void *ptr,
                       CUtensorMapDataType type,
                       std::initializer_list<cuuint64_t> dims,
                       std::initializer_list<cuuint64_t> strides,
                       std::initializer_list<unsigned> box,
                       CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_NONE) {
    CUtensorMap result{};
    unsigned step[] = {1, 1, 1, 1, 1};
    CUresult err = cuTensorMapEncodeTiled(&result,
                                          type,
                                          dims.size(),
                                          ptr,
                                          dims.begin(),
                                          strides.begin(),
                                          box.begin(),
                                          step,
                                          CU_TENSOR_MAP_INTERLEAVE_NONE,
                                          sw,
                                          CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (err != CUDA_SUCCESS) {
        fprintf(stderr, "descriptor failed %d\n", int(err));
        exit(2);
    }
    return result;
}
void setup(half *a, half *b, half *c) {
    CHECK(cudaMalloc(&packed, K * N * sizeof(half)));
    CHECK(cudaMalloc(&scale, N * sizeof(half)));
    std::vector<half> ones(N, __float2half(1.f));
    CHECK(cudaMemcpy(scale, ones.data(), 2 * N, cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&locks, 65536 * sizeof(int)));
    CHECK(cudaMemset(locks, 0, 65536 * sizeof(int)));
    mapA = descriptor(a, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, {K, M}, {2 * K}, {32, BM}, CU_TENSOR_MAP_SWIZZLE_64B);
    mapB = descriptor(packed,
                      CU_TENSOR_MAP_DATA_TYPE_INT32,
                      {64, N / WN, WN / 16, K / 8, 1},
                      {WN * 16, 256, N * 16, N * K * 2},
                      {64, BN / WN, WN / 16, 4, 1});
    mapS = descriptor(scale, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, {16, N / 16, 1, 1}, {32, 2 * N, 2 * N}, {16, BN / 16, 1, 1});
    mapC = descriptor(c,
                      CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
                      {64, M, N / 64},
                      {2 * N, 128},
                      {64, BM, BN / 64},
                      CU_TENSOR_MAP_SWIZZLE_128B);
}
void finish() {
    CHECK(cudaFree(packed));
    CHECK(cudaFree(scale));
    CHECK(cudaFree(locks));
}
void launch(const half *a, const half *b, half *c) {
    gemm_fp16_h11a_atomic<<<Grid, Threads, Smem>>>(mapA, mapB, mapC, c, mapS, locks);
    CHECK(cudaGetLastError());
}

// Independent, reproducible inputs. The first case uses small integers to
// check every result exactly. The second exercises FP16 accumulation error.
__global__ void fill(half *dst, int size, uint32_t seed, bool exact) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    uint32_t x = i ^ seed;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    x ^= x >> 16;
    float value = exact ? ((x & 1) ? 1.f : -1.f) * (1 + ((x >> 1) & 1)) : float(x >> 8) * 0x1p-24f - 0.5f;
    dst[i] = __float2half(value);
}

void init_inputs(half *a, half *b, bool exact) {
    fill<<<M * K / 256, 256>>>(a, M * K, 0x12345678u, exact);
    CHECK(cudaGetLastError());
    fill<<<K * N / 256, 256>>>(b, K * N, 0x9abcdef0u, exact);
    CHECK(cudaGetLastError());
    pack_b<<<K * N / 256, 256>>>(b, packed);
    CHECK(cudaGetLastError());
}

bool validate(half *a, half *b, half *c, float *ref, bool exact) {
    std::vector<half> out(M * N);
    std::vector<float> gold(M * N);
    CHECK(cudaMemcpy(out.data(), c, M * N * sizeof(half), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(gold.data(), ref, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    double err2 = 0, ref2 = 0, max_abs = 0;
    int nonfinite = 0;
    for (int i = 0; i < M * N; ++i) {
        double r = gold[i], diff = __half2float(out[i]) - r;
        if (!std::isfinite(diff)) {
            ++nonfinite;
            continue;
        }
        err2 += diff * diff;
        ref2 += r * r;
        max_abs = std::max(max_abs, std::abs(diff));
    }
    double rel = std::sqrt(err2 / ref2);
    bool ok = nonfinite == 0 && rel <= (exact ? 0.0 : 0.02);
    printf("%s count=%d nonfinite=%d max_abs=%.8g rel_L2=%.8g %s\n",
           exact ? "integer" : "uniform",
           M * N,
           nonfinite,
           max_abs,
           rel,
           ok ? "PASS" : "FAIL");
    std::vector<int> counters(65536);
    CHECK(cudaMemcpy(counters.data(), locks, counters.size() * sizeof(int), cudaMemcpyDeviceToHost));
    return ok && std::all_of(counters.begin(), counters.end(), [](int v) { return v == 0; });
}

void benchmark(const half *a, const half *b, half *c) {
    constexpr int warmup = 5, runs = 7, batch = 3;
    cudaEvent_t events[runs + 1];
    for (auto &e : events) CHECK(cudaEventCreate(&e));
    for (int i = 0; i < warmup; ++i) launch(a, b, c);
    CHECK(cudaEventRecord(events[0]));
    for (int i = 0; i < runs; ++i) {
        for (int j = 0; j < batch; ++j) launch(a, b, c);
        CHECK(cudaEventRecord(events[i + 1]));
    }
    CHECK(cudaEventSynchronize(events[runs]));
    std::vector<float> ms(runs);
    printf("warmup=%d runs=%d batch=%d samples_ms:", warmup, runs, batch);
    for (int i = 0; i < runs; ++i) {
        CHECK(cudaEventElapsedTime(&ms[i], events[i], events[i + 1]));
        ms[i] /= batch;
        printf(" %.6f", ms[i]);
    }
    std::sort(ms.begin(), ms.end());
    const double median = ms[runs / 2];
    printf("\nmin_ms=%.6f median_ms=%.6f max_ms=%.6f median_TFLOP/s=%.3f\n", ms.front(), median, ms.back(), 2.0 * M * N * K / (median * 1e9));
    for (auto e : events) CHECK(cudaEventDestroy(e));
}
}  // namespace

int main(int argc, char **argv) {
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("%s sm_%d%d M=%d N=%d K=%d FP16 inputs/acc/output stages=%d smem=%d\n", prop.name, prop.major, prop.minor, M, N, K, Stages, Smem);
    CHECK(cudaFuncSetAttribute(gemm_fp16_h11a_atomic, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem));
    half *a, *b, *c;
    float *ref;
    CHECK(cudaMalloc(&a, M * K * sizeof(half)));
    CHECK(cudaMalloc(&b, K * N * sizeof(half)));
    CHECK(cudaMalloc(&c, M * N * sizeof(half)));
    setup(a, b, c);
    if (argc == 2 && !strcmp(argv[1], "--profile")) {
        init_inputs(a, b, false);
        for (int i = 0; i < 6; ++i) launch(a, b, c);
        CHECK(cudaDeviceSynchronize());
        finish();
        CHECK(cudaFree(c));
        CHECK(cudaFree(b));
        CHECK(cudaFree(a));
        return EXIT_SUCCESS;
    }
    CHECK(cudaMalloc(&ref, M * N * sizeof(float)));
    bool ok = true;
    for (bool exact : {true, false}) {
        init_inputs(a, b, exact);
        CHECK(cudaMemset(c, 0xff, M * N * sizeof(half)));
        launch(a, b, c);
        reference_gemm(a, b, ref, M, N, K);
        ok &= validate(a, b, c, ref, exact);
        if (ok) {
            benchmark(a, b, c);
            ok &= validate(a, b, c, ref, exact);
        }
    }
    CHECK(cudaFree(ref));
    finish();
    CHECK(cudaFree(c));
    CHECK(cudaFree(b));
    CHECK(cudaFree(a));
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
