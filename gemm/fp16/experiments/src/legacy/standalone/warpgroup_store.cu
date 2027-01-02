// SPDX-License-Identifier: GPL-3.0-only
// warpgroup_store | mainline=- | baseline=permute_b | direction=selective-synchronization
// change=按 epilogue/gmem_writer.cuh:121 将写回与归约同步缩小到 128 个线程.
// 思路来源: Humming 2c3631b 固定形状重写，输入与校验沿用 ../shared/main.cu。CUDA 12.8，H20-3e。
// nvcc -O3 -std=c++17 -arch=sm_90a -lineinfo warpgroup_store.cu -lcublas -o warpgroup_store && ./warpgroup_store

#include "../cooperative.hpp"
#include <cuda_fp16.h>
#include <cuda/atomic>
#include <cstdint>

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

// 将每 32 列拆成两个 16 列片段，前半段归到前 64 列，后半段归到后 64 列。
__device__ __forceinline__ int b_col(int n) { return n % 32 / 16 * 64 + n / 32 * 16 + n % 16; }

__device__ __forceinline__ void prefetch(Stage& s, const half* a, const half* w, int step, bool valid) {
    int t = threadIdx.x;
    if (valid) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int row = t / 4 + 64 * i, vec = t % 4;
            copy16(&s.a[row][a_col(row, vec)], a + row * K + step * 32 + vec * 8);
            int n = i * 64 + t % 64, slab = t / 64;
            copy16(&s.b[slab][b_col(n)], w + ((step * 4 + slab) * N + n) * 8);
        }
    }
    // 收尾时也提交空组，保证 wait_group 1 始终等到当前组。
    asm volatile("cp.async.commit_group;" ::: "memory");
}

struct Acc {
    uint32_t d[2][16];  // 每线程 32 个 half2，一共 256 × 64 = 128 × 128 个结果。
};

// 一个 warpgroup 算 64×128。A、B 均驻留共享内存，描述符的地址和步长以 16 B 为单位。
__device__ __forceinline__ uint64_t base16(const void* p) { return (__cvta_generic_to_shared(p) >> 4) & 0x3fff; }

// 编译器约束防止跨异步区间复用累加寄存器。硬件同步由 fence、commit 和 wait 承担。
__device__ __forceinline__ void keep(Acc& c) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int r = 0; r < 16; ++r) asm volatile("" : "+r"(c.d[j][r]));
    }
}

__device__ __forceinline__ void issue(Acc& c, Stage& s, int part) {
    int group = threadIdx.x / 128;
    // A 为 64 B swizzle，8 行跨 32 个向量。B 无 swizzle，K+8 跨 128 个向量。
    uint64_t da = (2ull << 62) | (32ull << 32) | base16(&s.a[group * 64][part * 2]);
    keep(c);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint64_t db = (8ull << 32) | (128ull << 16) | base16(&s.b[part * 2][j * 64]);
        auto& d = c.d[j];
        asm volatile(
            "{ .reg .pred p;\n"
            "  setp.ne.b32 p, 1, 0;\n"
            "  wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}"
            : "+r"(d[0]),
              "+r"(d[1]),
              "+r"(d[2]),
              "+r"(d[3]),
              "+r"(d[4]),
              "+r"(d[5]),
              "+r"(d[6]),
              "+r"(d[7]),
              "+r"(d[8]),
              "+r"(d[9]),
              "+r"(d[10]),
              "+r"(d[11]),
              "+r"(d[12]),
              "+r"(d[13]),
              "+r"(d[14]),
              "+r"(d[15])
            : "l"(da), "l"(db)
            : "memory");
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void finish(Acc& c) {
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    keep(c);
}

// 三级环形缓冲。先装两级，每次消费两个 K=16 片段，空闲级接收 step+2。
__device__ __forceinline__ void accumulate(Acc& c, Stage* ring, const half* a, const half* w, int first, int count) {
    prefetch(ring[0], a, w, first, true);
    prefetch(ring[1], a, w, first + 1, count > 1);
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    // 只有当前槽和下一槽仍在使用，slot+2 已可写入。
    auto consume = [&](int slot, int i) {
        Stage& s = ring[slot];
        issue(c, s, 0);
        finish(c);
        __syncthreads();
        prefetch(ring[(slot + 2) % 3], a, w, first + i + 2, i + 2 < count);
        issue(c, s, 1);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        // 下一阶段已到达。等当前组完成后，才能在下一轮复用旧槽。
        finish(c);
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

// 两个 warpgroup 各负责连续 64 行。编号 0 留给整个 CTA 的 __syncthreads。
__device__ __forceinline__ void sync_writers() {
    unsigned id = 1 + threadIdx.x / 128;
    asm volatile("bar.sync %0, 128;" ::"r"(id) : "memory");
}

// 每个尾块由 8 或 9 个 CTA 产生，每个 warpgroup 单独计数。最后一段 K 先覆盖 C，其他段再用 half2 原子累加。
// 负数表示还需多少段，最后一次加一将计数恢复到 0，下一次 launch 可以直接复用。
__device__ __forceinline__ void publish(int* lock, int count, bool owner) {
    if (threadIdx.x % 128 == 0) {
        cuda::atomic_ref<int, cuda::thread_scope_device> ready(*lock);
        if (owner)
            ready.store(1 - count, cuda::memory_order_release);
        else
            ready.fetch_add(1, cuda::memory_order_release);
    }
    sync_writers();
}

// 复用已经排空的流水缓冲，把分散的 half2 片段整理成连续的 16 B 写回。
__device__ __forceinline__ int output_slot(int m, int n8) { return (n8 / 8 * 128 + m) * 8 + ((n8 % 8) ^ (m % 8)); }

__device__ __forceinline__ void scatter(Acc& c, uint4* out, const half* scale) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            // 一个 warp 负责 16 行。相邻两个寄存器对应同列、相隔 8 行的两个 half2。
            int m = warp * 16 + lane / 4 + r % 2 * 8;
            // 逆置换 b_col，把两个 64 列片段穿插回原来的 32 列分组。
            int n8 = r / 4 * 4 + j * 2 + r % 4 / 2;
            half2 factor = *reinterpret_cast<const half2*>(scale + 8 * n8 + 2 * (lane % 4));
            auto dst = reinterpret_cast<half2*>(&out[output_slot(m, n8)]);
            dst[lane % 4] = __hmul2(*reinterpret_cast<half2*>(&c.d[j][r]), factor);
        }
    }
    sync_writers();
}

__device__ __forceinline__ void write_tile(uint4* out, half* dst, int* lock, int slices, bool owner) {
    // 只有处理最后一段 K 的 CTA 能覆盖旧输出。其余 CTA 等待它发布。
    if (lock && !owner) {
        if (threadIdx.x % 128 == 0) {
            cuda::atomic_ref<int, cuda::thread_scope_device> ready(*lock);
            while (ready.load(cuda::memory_order_acquire) >= 0) __nanosleep(32);
        }
        sync_writers();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int v = threadIdx.x % 128 + 128 * i;
        int m = threadIdx.x / 128 * 64 + v / 8 % 64, n8 = v / 512 * 8 + v % 8;
        uint4 value = out[output_slot(m, n8)];
        auto p = reinterpret_cast<uint4*>(dst + m * N + n8 * 8);
        if (!lock || owner)
            *p = value;
        else {
#pragma unroll
            for (int q = 0; q < 4; ++q) atomicAdd(reinterpret_cast<half2*>(p) + q, reinterpret_cast<half2*>(&value)[q]);
        }
    }
    sync_writers();
    if (lock) publish(lock, slices, owner);
    // 下一块的加载会跨组复用整个 ring，切换前两个组必须都已读完。
    __syncthreads();
}

// 默认 M=4096, N=8192, K=8192. 输入 A[M,K], B[K,N], 输出 C[M,N], 均为行主序 FP16.
// B 预排为 w[K/8,N,8], scale[N] 为 FP16 单位列系数, locks[40] 为 int32 工作区.
// grid(156,1,1), block(256,1,1) = 8 warps. 每 CTA 处理 128x128x32, 尾轮沿 K 切分.
// 两个 warpgroup 沿 M 各算 64x128, 每组 4 warps. 每线程累加 64 个 FP16 值.
// void *args[] = {&a, &w, &c, &scale, &locks};
// cudaLaunchCooperativeKernel((void*)gemm, Blocks, 256, args);
__global__ void __launch_bounds__(256, 2) gemm(const half* a, const half* w, half* c, const half* scale, int* locks) {
    __shared__ __align__(1024) Stage ring[3];
    // 13 轮整块。余下 20×256 个 K 分块展平，每个 CTA 领取至多 33 个。
    constexpr int full = Tiles / Blocks * Blocks;
    constexpr int tail = (Tiles - full) * Steps;
    constexpr int share = (tail + Blocks - 1) / Blocks;
    static_assert(full == 2028 && share == 33);

    // id 定位 C 的 128×128 块，first 和 count 以 32 个 K 元素为单位。
    auto tile = [&](int id, int first, int count) {
        // 同一组八个 M 块先共享 B 的同一列块。
        int row = (id / 512 * 8 + id % 8) * 128, col = id % 512 / 8 * 128;
        Acc frag = {};
        accumulate(frag, ring, a + row * K, w + col * 8, first, count);
        auto out = reinterpret_cast<uint4*>(ring);
        scatter(frag, out, scale + col);

        int t = id - full;
        // 首段和末段的 CTA 编号之差加一，包含跨 tile 的两个残段。
        int slices = t < 0 ? 1 : ((t + 1) * Steps - 1) / share - t * Steps / share + 1;
        write_tile(out, c + row * N + col, t < 0 ? nullptr : locks + t * 2 + threadIdx.x / 128, slices, first + count == Steps);
    };

    for (int id = blockIdx.x; id < full; id += Blocks) tile(id, 0, Steps);
    // 区间可能横跨两个 tile，每个区间先完成前一块，再从 K=0 进入下一块。
    int pos = blockIdx.x * share, end = min(pos + share, tail);
    while (pos < end) {
        int first = pos % Steps;
        int count = min(end - pos, Steps - first);
        tile(full + pos / Steps, first, count);
        pos += count;
    }
}

// 以下仅为独立验证和计时。预排 B、创建 cuBLAS 参考、分配内存均在计时区间外。
constexpr int LockCount = 40;

int main(int argc, char **argv) {
    return benchmark<Blocks, LockCount>(argc, argv, gemm, [](auto a, auto w, auto c, auto scale, auto locks) {
        void *args[] = {&a, &w, &c, &scale, &locks};
        CHECK(cudaLaunchCooperativeKernel((void *)gemm, Blocks, 256, args));
    });
}
