// SPDX-License-Identifier: GPL-3.0-only
// mma | mainline=- | baseline=- | direction=baseline
// change=接续 LeetCUDA 的 128 x 128 x 32 分块, 预排 B, 固定 156 个常驻 CTA.
// 思路来源: Humming 2c3631b 固定形状重写，输入与校验沿用 ../shared/main.cu。CUDA 12.8，H20-3e。
// nvcc -O3 -std=c++17 -arch=sm_90a -lineinfo mma.cu -lcublas -o mma && ./mma

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda/atomic>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr int M = 4096, N = 8192, K = 8192;
constexpr int Tiles = (M / 128) * (N / 128), Steps = K / 32, Blocks = 156;
static_assert(Tiles == 2048 && Steps == 256 && Blocks == 78 * 2);

// 一个 stage 保存 A[128,32] 和 B[4,128,8]，各 8 KiB。布局的单位是 16 字节。
struct alignas(128) Stage {
    uint4 a[128][4];
    uint4 b[4][128];
};
static_assert(sizeof(Stage) == 16384);

__device__ __forceinline__ void copy16(uint4* dst, const half* src) {
    unsigned addr = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" ::"r"(addr), "l"(src) : "memory");
}

// 64 B swizzle。每两行一个 XOR 掩码，低两位选择 8 个 half。
__device__ __forceinline__ int a_col(int row, int vec) { return vec ^ ((row / 2) % 4); }

__device__ __forceinline__ void prefetch(Stage& s, const half* a, const half* w, int step, bool valid) {
    int t = threadIdx.x;
    if (valid) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int row = t / 4 + 64 * i, vec = t % 4;
            copy16(&s.a[row][a_col(row, vec)], a + row * K + step * 32 + vec * 8);
            int n = i * 64 + t % 64, slab = t / 64;
            copy16(&s.b[slab][n], w + ((step * 4 + slab) * N + n) * 8);
        }
    }
    // 收尾时也提交空组，保证 wait_group 1 始终等到当前组。
    asm volatile("cp.async.commit_group;" ::: "memory");
}

struct Acc {
    uint32_t d[2][16];  // 每线程 32 个 half2，一共 256 × 64 = 128 × 128 个结果。
};

// 一个 warp 算 64×32。每行 16 个元素的 A 由四个 8×8 子块组成。
struct Fragment {
    uint32_t a[4][4], b[2][2][2];
};
__device__ __forceinline__ void load_fragment(Fragment& frag, Stage& s, int part) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    auto& a = frag.a;
    auto& b = frag.b;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int m = warp / 4 * 64 + i * 16 + lane % 16;
        unsigned addr = __cvta_generic_to_shared(&s.a[m][a_col(m, 2 * part + lane / 16)]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[i][0]), "=r"(a[i][1]), "=r"(a[i][2]), "=r"(a[i][3])
                     : "r"(addr)
                     : "memory");
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            int col = (warp % 4) * 32 + j * 16 + n * 8 + lane % 8;
            unsigned addr = __cvta_generic_to_shared(&s.b[2 * part + lane % 16 / 8][col]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b[j][n][0]), "=r"(b[j][n][1]) : "r"(addr) : "memory");
        }
    }
}
__device__ __forceinline__ void compute(Acc& c, const Fragment& frag) {
    auto& a = frag.a;
    auto& b = frag.b;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                int r = i * 4 + n * 2;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                             : "+r"(c.d[j][r]), "+r"(c.d[j][r + 1])
                             : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]), "r"(b[j][n][0]), "r"(b[j][n][1]));
            }
        }
    }
}

// 三级环形缓冲。先装两级，每次消费两个 K=16 片段，空闲级接收 step+2。
__device__ __forceinline__ void accumulate(Acc& c, Stage* ring, const half* a, const half* w, int first, int count) {
    prefetch(ring[0], a, w, first, true);
    prefetch(ring[1], a, w, first + 1, count > 1);
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    // 两套寄存器交替装载，先取下一个片段，再算当前片段。
    Fragment lo, hi;
    load_fragment(lo, ring[0], 0);
    // 只有当前槽和下一槽仍在使用，slot+2 已可写入。
    auto consume = [&](int slot, int i) {
        Stage& s = ring[slot];
        load_fragment(hi, s, 1);
        compute(c, lo);
        __syncthreads();
        prefetch(ring[(slot + 2) % 3], a, w, first + i + 2, i + 2 < count);

        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if (i + 1 < count) load_fragment(lo, ring[(slot + 1) % 3], 0);
        compute(c, hi);
    };
    // 整圈和尾段分开，尾段可能只含一个 K 块，仍从槽 0 开始。
    int full = count / 3 * 3;
#pragma unroll 1
    for (int i = 0; i < full; i += 3) {
#pragma unroll
        for (int slot = 0; slot < 3; ++slot) consume(slot, i + slot);
    }
#pragma unroll
    for (int slot = 0; slot < 2; ++slot)
        if (full + slot < count) consume(slot, full + slot);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

// 复用已经排空的流水缓冲，把分散的 half2 片段整理成连续的 16 B 写回。
__device__ __forceinline__ int output_slot(int m, int n8) { return (n8 / 8 * 128 + m) * 8 + ((n8 % 8) ^ (m % 8)); }

__device__ __forceinline__ void scatter(Acc& c, uint4* out, const half* scale) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            int m = warp / 4 * 64 + r / 4 * 16 + lane / 4 + r % 2 * 8;
            int n8 = warp % 4 * 4 + j * 2 + r % 4 / 2;
            half2 factor = *reinterpret_cast<const half2*>(scale + 8 * n8 + 2 * (lane % 4));
            auto dst = reinterpret_cast<half2*>(&out[output_slot(m, n8)]);
            dst[lane % 4] = __hmul2(*reinterpret_cast<half2*>(&c.d[j][r]), factor);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void write_tile(uint4* out, half* dst) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int v = threadIdx.x + 256 * i;
        int m = v / 8 % 128, n8 = v / 1024 * 8 + v % 8;
        uint4 value = out[output_slot(m, n8)];
        auto p = reinterpret_cast<uint4*>(dst + m * N + n8 * 8);
        *p = value;
    }
    __syncthreads();
}

__global__ void __launch_bounds__(256, 2) gemm(const half* a, const half* w, half* c, const half* scale, int* locks) {
    __shared__ __align__(1024) Stage ring[3];
    // id 定位 C 的 128×128 块，first 和 count 以 32 个 K 元素为单位。
    auto tile = [&](int id, int first, int count) {
        int row = id / 64 * 128, col = id % 64 * 128;
        Acc frag = {};
        accumulate(frag, ring, a + row * K, w + col * 8, first, count);
        auto out = reinterpret_cast<uint4*>(ring);
        scatter(frag, out, scale + col);
        write_tile(out, c + row * N + col);
    };
    for (int id = blockIdx.x; id < Tiles; id += Blocks) tile(id, 0, Steps);
}

// 以下仅为独立验证和计时。预排 B、创建 cuBLAS 参考、分配内存均在计时区间外。
void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA line %d: %s\n", line, cudaGetErrorString(status));
        exit(1);
    }
}
#define CHECK(op) check((op), __LINE__)
void blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS status %d\n", int(status));
        exit(1);
    }
}

__global__ void pack(const half* b, half* w, half* scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = i / N, n = i % N;
    w[(k / 8 * N + n) * 8 + k % 8] = b[i];
    if (i < N) scale[i] = __float2half(1.f);
}
__global__ void fill(half* dst, int size, uint32_t seed, bool exact) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    uint32_t x = i ^ seed;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    x ^= x >> 16;
    float value = exact ? ((x & 1) ? 1.f : -1.f) * (1 + ((x >> 1) & 1)) : float(x >> 8) * 0x1p-24f - 0.5f;
    dst[i] = __float2half(value);
}

void init_inputs(half* a, half* b, bool exact) {
    fill<<<M * K / 256, 256>>>(a, M * K, 0x12345678u, exact);
    CHECK(cudaGetLastError());
    fill<<<K * N / 256, 256>>>(b, K * N, 0x9abcdef0u, exact);
    CHECK(cudaGetLastError());
}

int main() {
    cudaDeviceProp info{};
    CHECK(cudaGetDeviceProperties(&info, 0));
    int active = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, gemm, 256, 0));
    printf("%s SM=%d resident=%d CTAs/SM\n", info.name, info.multiProcessorCount, active);
    // 归约有跨 CTA 依赖。所有版本都用同样的协作启动，保证全部 CTA 可同时驻留。
    if (!info.cooperativeLaunch || info.major != 9 || active * info.multiProcessorCount < Blocks) return 2;
    half *a, *b, *w, *c, *scale;
    float* ref;
    int* locks;
    CHECK(cudaMalloc(&a, M * K * sizeof(half)));
    CHECK(cudaMalloc(&b, K * N * sizeof(half)));
    CHECK(cudaMalloc(&w, K * N * sizeof(half)));
    CHECK(cudaMalloc(&c, M * N * sizeof(half)));
    CHECK(cudaMalloc(&ref, M * N * sizeof(float)));
    CHECK(cudaMalloc(&scale, N * sizeof(half)));
    CHECK(cudaMalloc(&locks, 20 * sizeof(int)));
    CHECK(cudaMemset(locks, 0, 20 * sizeof(int)));
    void* args[] = {&a, &w, &c, &scale, &locks};
    auto launch = [&]() {
        CHECK(cudaLaunchCooperativeKernel((void*)gemm, Blocks, 256, args));
        CHECK(cudaGetLastError());
    };
    cublasHandle_t handle;
    blas(cublasCreate(&handle));
    float alpha = 1, beta = 0;
    std::vector<half> out(M * N);
    std::vector<float> gold(M * N);
    for (bool exact : {true, false}) {
        init_inputs(a, b, exact);
        pack<<<K * N / 256, 256>>>(b, w, scale);
        CHECK(cudaGetLastError());
        // cuBLAS 使用列主序，以原始 B 计算 C^T = B^T A^T。
        blas(cublasGemmEx(handle,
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
        CHECK(cudaMemcpy(gold.data(), ref, M * N * sizeof(float), cudaMemcpyDeviceToHost));
        auto validate = [&]() {
            CHECK(cudaMemcpy(out.data(), c, M * N * sizeof(half), cudaMemcpyDeviceToHost));
            int state[20];
            CHECK(cudaMemcpy(state, locks, sizeof(state), cudaMemcpyDeviceToHost));
            for (int v : state)
                if (v != 0) {
                    fprintf(stderr, "unfinished reduction %d\n", v);
                    exit(3);
                }
            double err = 0, norm = 0, worst = 0;
            for (int i = 0; i < M * N; ++i) {
                double v = gold[i], diff = __half2float(out[i]) - v;
                if (!std::isfinite(diff)) {
                    fprintf(stderr, "nonfinite C[%d]\n", i);
                    exit(4);
                }
                err += diff * diff;
                norm += v * v;
                worst = std::max(worst, std::abs(diff));
            }
            double rel = std::sqrt(err / norm);
            printf("%s count=%d max_abs=%.8g rel_L2=%.8g\n", exact ? "integer" : "uniform", M * N, worst, rel);
            if (!(rel <= (exact ? 0.0 : 0.02))) exit(5);
        };
        CHECK(cudaMemset(c, 0xff, M * N * sizeof(half)));
        launch();
        validate();
        constexpr int runs = 7, batch = 3;
        cudaEvent_t events[runs + 1];
        for (auto& e : events) CHECK(cudaEventCreate(&e));
        for (int i = 0; i < 5; ++i) launch();
        CHECK(cudaEventRecord(events[0]));
        for (int i = 0; i < runs; ++i) {
            for (int j = 0; j < batch; ++j) launch();
            CHECK(cudaEventRecord(events[i + 1]));
        }
        CHECK(cudaEventSynchronize(events[runs]));
        validate();
        printf("%s samples_us", exact ? "integer" : "uniform");
        float us[runs];
        for (int i = 0; i < runs; ++i) {
            CHECK(cudaEventElapsedTime(&us[i], events[i], events[i + 1]));
            us[i] *= 1000.f / batch;
            printf(" %.4f", us[i]);
        }
        std::sort(us, us + runs);
        printf("\nmedian_ms=%.6f TFLOP/s=%.3f PASS\n", us[3] / 1000, 2.0 * M * N * K / (us[3] * 1e6));
        for (auto e : events) CHECK(cudaEventDestroy(e));
    }
    blas(cublasDestroy(handle));
    CHECK(cudaFree(locks));
    CHECK(cudaFree(ref));
    CHECK(cudaFree(scale));
    CHECK(cudaFree(c));
    CHECK(cudaFree(w));
    CHECK(cudaFree(b));
    CHECK(cudaFree(a));
}
