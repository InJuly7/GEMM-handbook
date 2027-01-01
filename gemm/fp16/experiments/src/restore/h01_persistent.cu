// SPDX-License-Identifier: GPL-3.0-only
// h01_persistent | mainline=- | baseline=h00_mma | direction=persistent-scheduling | change=常驻 156 个 CTA 依次领取输出块
// 思路来源: Humming 2c3631b (Apache-2.0), extracted dense specialization. Driver adapted from SM80 (GPL-3.0).
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a h01_persistent.cu -lcublas -o bench && ./bench
// Standalone dense FP16 specialization. K32 stages, 16-byte vector copies.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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
__global__ void pack_b(const half *src, half *dst) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = i / N, n = i % N;
    dst[((k / 8) * N + n) * 8 + k % 8] = src[i];
}
void setup(half *a, half *b, half *c) {
    CHECK(cudaMalloc(&packed, K * N * sizeof(half)));
    CHECK(cudaMalloc(&scale, N * sizeof(half)));
    std::vector<half> ones(N, __float2half(1.f));
    CHECK(cudaMemcpy(scale, ones.data(), 2 * N, cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&locks, 65536 * sizeof(int)));
    CHECK(cudaMemset(locks, 0, 65536 * sizeof(int)));
}
void finish() {
    CHECK(cudaFree(packed));
    CHECK(cudaFree(scale));
    CHECK(cudaFree(locks));
}
void launch(const half *a, const half *b, half *c) {
    gemm_fp16_h01_persistent<<<Grid, Threads, Smem>>>(a, packed, c, scale, locks);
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
    CHECK(cudaFuncSetAttribute(gemm_fp16_h01_persistent, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem));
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
