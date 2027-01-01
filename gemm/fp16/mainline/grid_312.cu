// SPDX-License-Identifier: GPL-3.0-only
// grid_312 | wgmma_panel | persistent-scheduling | 常驻 312 个 CTA 轮流领取输出块
// 思路来源: LeetCUDA 8cf84d6, SM90a FP16, WGMMA SS using native row-major inputs.
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a grid_312.cu -lcublas -o bench && ./bench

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

__global__ void __launch_bounds__(256) gemm_fp16_grid_312(const half *__restrict__ A, const half *__restrict__ B, half *__restrict__ C, int M, int N, int K) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    // A resident CTA visits tiles separated by the grid size.
    for (int tile = blockIdx.x; tile < (M / 128) * (N / 128); tile += gridDim.x) {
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
constexpr int Smem = Stages * TileK * (BM + BN) * sizeof(half);
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>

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
constexpr int Stripe = BlockSwizzle ? 2048 : N;
static_assert(M % BM == 0 && N % Stripe == 0 && Stripe % BN == 0 && K % TileK == 0 && K / TileK >= Stages - 1);

void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA line %d: %s\n", line, cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}
#define CHECK(call) check((call), __LINE__)

void launch(const half *a, const half *b, half *c) {
    dim3 grid(312);
    gemm_fp16_grid_312<<<grid, 256, Smem>>>(a, b, c, M, N, K);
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
    return ok;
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
    if (Smem > 49152) CHECK(cudaFuncSetAttribute(gemm_fp16_grid_312, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem));
    half *a, *b, *c;
    float *ref;
    CHECK(cudaMalloc(&a, M * K * sizeof(half)));
    CHECK(cudaMalloc(&b, K * N * sizeof(half)));
    CHECK(cudaMalloc(&c, M * N * sizeof(half)));
    if (argc == 2 && !strcmp(argv[1], "--profile")) {
        init_inputs(a, b, false);
        for (int i = 0; i < 6; ++i) launch(a, b, c);
        CHECK(cudaDeviceSynchronize());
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
    CHECK(cudaFree(c));
    CHECK(cudaFree(b));
    CHECK(cudaFree(a));
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
