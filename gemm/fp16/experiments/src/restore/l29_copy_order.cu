// SPDX-License-Identifier: GPL-3.0-only
// l29_copy_order | mainline=- | baseline=l28_reuse | direction=instruction-level-parallelism | change=按上游顺序先发 A 两片再发 B 两片, 仍为一个组
// 思路来源: LeetCUDA 8cf84d6 · hgemm_mma_stage_swizzle.cu · SM90a · CUDA 12.8
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a l29_copy_order.cu -lcublas -o bench && ./bench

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
constexpr int Smem = Stages * TileK * (BM + BN + 8) * sizeof(half);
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
    dim3 grid(Stripe / BN, M / BM, N / Stripe);
    gemm<<<grid, 256, Smem>>>(a, b, c, M, N, K);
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
    if (Smem > 49152) CHECK(cudaFuncSetAttribute(gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem));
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
