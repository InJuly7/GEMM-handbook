// SPDX-License-Identifier: Apache-2.0
// ws | mainline=prmt | baseline=prmt | direction=warp-specialization | change=拆出生产组
// Humming 2c3631b, SM90a. Dense CUDA/PTX adaptation, fixed dimensions.
#include "../benchmark.hpp"

// 每次调用每线程消费 4 个打包权重字 Q 和 1 个尺度字 S, 生成 8 个寄存器 R.
// 一个 Q 含 8 个 E2M1, 共用 S 中的一个指数 e (1..12). 每个字节的符号位为 3 和 7.
__device__ __forceinline__ void decode(const unsigned *q, unsigned *r, unsigned s) {
#pragma unroll
    for (unsigned ld_reg_Q_c = 0; ld_reg_Q_c < 4; ++ld_reg_Q_c) {
        const unsigned ld_reg_S_c = ld_reg_Q_c;
        const unsigned e = (s >> (8 * ld_reg_S_c)) & 255u;
        const unsigned w = q[ld_reg_Q_c];

        // Build the eight scaled E4M3 magnitudes as two little-endian tables.
        const unsigned lo = e * 0x08080800u + 0x0c080000u;
        const unsigned hi = e * 0x08080808u + 0x1c181410u;
        const unsigned sel = w & 0x77777777u;
        const unsigned st_reg_R_c = 2 * ld_reg_Q_c;
        r[st_reg_R_c] = __byte_perm(lo, hi, sel) | ((w << 4) & 0x80808080u);
        r[st_reg_R_c + 1] = __byte_perm(lo, hi, sel >> 16) | (w & 0x80808080u);
    }
    // RS 要求每 4 个寄存器交换中间两个, 不改变元素值.
#pragma unroll
    for (unsigned ld_reg_R_c = 0; ld_reg_R_c < 8; ld_reg_R_c += 4) {
        const unsigned st_reg_R_c = ld_reg_R_c;
        const unsigned t = r[ld_reg_R_c + 1];
        r[st_reg_R_c + 1] = r[ld_reg_R_c + 2];
        r[st_reg_R_c + 2] = t;
    }
}

#define CP_ASYNC_CA(dst, src, bytes) \
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;" ::"r"(unsigned(__cvta_generic_to_shared(dst))), "l"(src), "n"(bytes) : "memory")
#define WGMMA_FENCE() asm volatile("wgmma.fence.sync.aligned;" ::: "memory")
#define WGMMA_COMMIT_GROUP() asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory")
#define WGMMA_WAIT_GROUP(n) asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(n) : "memory")
#define WGMMA_REG_FENCE(x) asm volatile("" : "+f"(x)::"memory")
#define WGMMA_M64N64K32_F32E4M3E4M3(d, b, a)                                                                   \
    asm volatile(                                                                                              \
        "{ .reg .pred p; setp.ne.b32 p, %37, 0; "                                                              \
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "                                                \
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"                                              \
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1; }" \
        : "+f"(d[0]),                                                                                          \
          "+f"(d[1]),                                                                                          \
          "+f"(d[2]),                                                                                          \
          "+f"(d[3]),                                                                                          \
          "+f"(d[4]),                                                                                          \
          "+f"(d[5]),                                                                                          \
          "+f"(d[6]),                                                                                          \
          "+f"(d[7]),                                                                                          \
          "+f"(d[8]),                                                                                          \
          "+f"(d[9]),                                                                                          \
          "+f"(d[10]),                                                                                         \
          "+f"(d[11]),                                                                                         \
          "+f"(d[12]),                                                                                         \
          "+f"(d[13]),                                                                                         \
          "+f"(d[14]),                                                                                         \
          "+f"(d[15]),                                                                                         \
          "+f"(d[16]),                                                                                         \
          "+f"(d[17]),                                                                                         \
          "+f"(d[18]),                                                                                         \
          "+f"(d[19]),                                                                                         \
          "+f"(d[20]),                                                                                         \
          "+f"(d[21]),                                                                                         \
          "+f"(d[22]),                                                                                         \
          "+f"(d[23]),                                                                                         \
          "+f"(d[24]),                                                                                         \
          "+f"(d[25]),                                                                                         \
          "+f"(d[26]),                                                                                         \
          "+f"(d[27]),                                                                                         \
          "+f"(d[28]),                                                                                         \
          "+f"(d[29]),                                                                                         \
          "+f"(d[30]),                                                                                         \
          "+f"(d[31])                                                                                          \
        : "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "l"(a), "r"(1))
#define MBARRIER_INIT(p, n) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(p), "r"(n) : "memory")
#define MBARRIER_WAIT(p, phase)                                                                                                                 \
    asm volatile("{ .reg .pred ready; WAIT: mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], %1; @!ready bra WAIT; }" ::"r"(p), "r"(phase) \
                 : "memory")
#define MBARRIER_ARRIVE(p) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(p) : "memory")
#define CP_ASYNC_MBARRIER(p) asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(p) : "memory")
#define BAR_SYNC(id, n) asm volatile("bar.sync %0, %1;" ::"r"(id), "n"(n) : "memory")
#define SETMAXNREG_DEC(n) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(n))
#define SETMAXNREG_INC(n) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(n))

constexpr int BM = 64, BN = 256, BK = 128, Stages = 3;
constexpr int Threads = 384, MathThreads = 256, LoadThreads = 128;
constexpr int StageBytes = 0 + BM * BK + BN * BK / 2 + BN * BK / 32;
constexpr int OutputOffset = 2048 + (Stages)*StageBytes;
constexpr int Smem = OutputOffset + BM * BN * sizeof(half);
static_assert(Smem == 111616 && Smem <= 227 * 1024);

// A[M,K] E4M3, B[N,K] E2M1 (每 32 个 K 一组), FP32 累加, C[M,N] FP16.
// M=4096, N=K=8192. AS[M] 和 BS2[1] 为 FP32, BS[K/32,N] 为指数. B 按 K32 面板预排.
// CTA 64x256x128, 3 级. grid(2048), block(384). 线程 0..255 计算, 末组 128 线程搬运.
// 每个 warpgroup 计算 64x128, 共享 A 描述符. 每个计算线程写 64 个 FP16.
// gemm_w4a8_ws<<<grid,Threads,Smem>>>(reinterpret_cast<const unsigned char *>(a), b, c, as, bs, bs2);
__global__ void __launch_bounds__(Threads, 1)
    gemm_w4a8_ws(const unsigned char *A, const unsigned *B, half *C, const float *AS, const unsigned char *BS, const float *BS2) {
    extern __shared__ __align__(1024) unsigned char smem[];
    const int tid = threadIdx.x;
    constexpr int Panels = K / BK;
    constexpr int Fragments = BK / 32;
    auto panel = [&](int stage) { return smem + 2048 + stage * StageBytes; };
    const unsigned base = __cvta_generic_to_shared(smem);
    auto full = [&](int stage) { return base + 8 * stage; };
    auto empty = [&](int stage) { return base + 8 * (Stages + 1 + stage); };
    if (tid == 0) {
        for (int s = 0; s < Stages; ++s) {
            MBARRIER_INIT(full(s), 128);
            MBARRIER_INIT(empty(s), MathThreads);
        }
        MBARRIER_INIT(full(Stages), LoadThreads);
        MBARRIER_INIT(empty(Stages), MathThreads);
    }
    __syncthreads();
    auto load_stage = [&](int row, int col, int k, int stage) {
        const int loader = tid - MathThreads;
        auto *dst = panel(stage);
        // A 每线程 4x16 个 E4M3, 逻辑列按行号低三位做 XOR.
        constexpr int elems_A = (BM * BK + LoadThreads - 1) / LoadThreads;
#pragma unroll
        for (int i = 0; i < elems_A; i += 16) {
            const int offset = loader * 16 + i * LoadThreads;
            const int st_smem_A_r = offset / BK;
            const int ld_gmem_A_r = row + st_smem_A_r;
            const int ld_gmem_A_c = k + offset % BK;
            const int st_smem_A_c = offset % BK ^ ((st_smem_A_r % 8) * 16);
            CP_ASYNC_CA(dst + st_smem_A_r * BK + st_smem_A_c, A + ld_gmem_A_r * K + ld_gmem_A_c, 16);
        }
        // B 每线程 8x32, 每次 4 字即 32 个 E2M1, 每轮跨 LoadThreads 个向量.
        {
            constexpr int elems = Fragments * BN * 4;
#pragma unroll
            for (int i = 0; i < (elems + LoadThreads - 1) / LoadThreads; i += 4) {
                const int off = loader * 4 + i * LoadThreads;
                const int st_smem_B_r = off / (BN * 4);
                const int st_smem_B_c = off % (BN * 4);
                const int ld_gmem_B_r = k / 32 + st_smem_B_r;
                const int ld_gmem_B_c = col * 4 + st_smem_B_c;
                auto *st_smem_B = reinterpret_cast<unsigned *>(dst + BM * BK) + st_smem_B_r * BN * 4 + st_smem_B_c;
                const auto *ld_gmem_B = B + ld_gmem_B_r * N * 4 + ld_gmem_B_c;
                CP_ASYNC_CA(st_smem_B, ld_gmem_B, 16);
            }
        }
        // BS 前 64 个线程各 16 个, 每次 16 个指数, 每轮跨 LoadThreads 个向量.
        {
            constexpr int elems = Fragments * BN;
#pragma unroll
            for (int i = 0; i < (elems + LoadThreads - 1) / LoadThreads; i += 16) {
                const int off = loader * 16 + i * LoadThreads;
                if (off < elems) {
                    const int st_smem_BS_r = off / (BN);
                    const int st_smem_BS_c = off % (BN);
                    const int ld_gmem_BS_r = k / 32 + st_smem_BS_r;
                    const int ld_gmem_BS_c = col + st_smem_BS_c;
                    auto *st_smem_BS = reinterpret_cast<unsigned char *>(dst + BM * BK + BN * BK / 2) + st_smem_BS_r * BN + st_smem_BS_c;
                    const auto *ld_gmem_BS = BS + ld_gmem_BS_r * N + ld_gmem_BS_c;
                    CP_ASYNC_CA(st_smem_BS, ld_gmem_BS, 16);
                }
            }
        }
        CP_ASYNC_MBARRIER(full(stage));
    };
    auto load_scales = [&](int row) {
        // 前 16 个搬运线程各取 4 个行尺度, 线程 0 还取 1 个全局尺度.
        const int loader = tid - MathThreads;
        float *st_smem_AS = reinterpret_cast<float *>(smem + 1536);
        const int st_smem_AS_r = loader * 4;
        const int ld_gmem_AS_r = row + st_smem_AS_r;
        if (st_smem_AS_r < BM && ld_gmem_AS_r < M) {
            CP_ASYNC_CA(st_smem_AS + st_smem_AS_r, AS + ld_gmem_AS_r, 16);
        }
        if (!loader) CP_ASYNC_CA(st_smem_AS + BM, BS2, 4);
        CP_ASYNC_MBARRIER(full(Stages));
    };
    constexpr int Rows = (M + BM - 1) / BM, Cols = N / BN;
    auto tile_coords = [](int tile) { return make_int2(tile / Cols * BM, tile % Cols * BN); };
    // 跨 tile 从槽 0 重新开始, 每次复用同一槽都要翻转相位.
    auto phase = [](int round, int p) { return ((p / Stages) + round * ((Panels + Stages - 1 - p % Stages) / Stages)) & 1; };
    if (tid >= MathThreads) {
        SETMAXNREG_DEC(160);
        for (int tile = blockIdx.x, round = 0; tile < Rows * Cols; tile += gridDim.x, ++round) {
            const int2 pos = tile_coords(tile);
            MBARRIER_WAIT(empty(Stages), (round + 1) & 1);
#pragma unroll 1
            for (int p = 0; p < Panels; ++p) {
                const int stage = p % Stages;
                MBARRIER_WAIT(empty(stage), phase(round, p) ^ 1);
                load_stage(pos.x, pos.y, p * BK, stage);
            }
            load_scales(pos.x);
        }
    } else {
        SETMAXNREG_INC(160);
        // 每线程每个 K32 从共享内存读 4 字 B 和 1 字 BS, 展开成 8 个 E4M3x4.
        const int warp = tid / 32, lane = tid % 32;
        const int ld_smem_B_c = (warp * 32 + lane) * 4;
        const int ld_smem_BS_c = (warp / 2) * 64 + (lane / 4) * 8 + (warp % 2) * 4;
        for (int tile = blockIdx.x, round = 0; tile < Rows * Cols; tile += gridDim.x, ++round) {
            const int2 pos = tile_coords(tile);
            auto wait_stage = [&](int p) { MBARRIER_WAIT(full(p % Stages), phase(round, p)); };
            alignas(16) unsigned q[4];
            unsigned scale;
            auto read_b = [&](int stage, int frag) {
                const auto *ld_smem_B = reinterpret_cast<const unsigned *>(panel(stage) + BM * BK);
                const int ld_smem_B_r = frag;
                const auto *src = ld_smem_B + ld_smem_B_r * BN * 4 + ld_smem_B_c;
                *reinterpret_cast<uint4 *>(q) = *reinterpret_cast<const uint4 *>(src);
            };
            auto read_bs = [&](int stage, int frag) {
                const auto *ld_smem_BS = panel(stage) + BM * BK + BN * BK / 2;
                const int ld_smem_BS_r = frag;
                scale = *reinterpret_cast<const unsigned *>(ld_smem_BS + ld_smem_BS_r * BN + ld_smem_BS_c);
            };
            float acc[BM] = {};
            unsigned r[8];
            auto issue = [&](int stage, int frag) {
                // RS 用 B 作为左操作数. 右侧描述符指向 A 的 K32 子面板, 单位 16 B.
                constexpr int width = 128;
                const int ld_smem_A_r = 0;
                const int ld_smem_A_c = frag * 32 % width;
                const unsigned addr = __cvta_generic_to_shared(panel(stage) + ld_smem_A_r * width + ld_smem_A_c);
                const uint64_t desc = (uint64_t(128 / width) << 62) | (uint64_t(width / 2) << 32) | (addr >> 4);
#pragma unroll
                for (int i = 0; i < BM; ++i) WGMMA_REG_FENCE(acc[i]);
                WGMMA_FENCE();
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int ld_reg_R_c = i * 4;
                    const int st_reg_C_r = i * (BM / 2);
                    WGMMA_M64N64K32_F32E4M3E4M3((acc + st_reg_C_r), (r + ld_reg_R_c), desc);
                }
                WGMMA_COMMIT_GROUP();
            };
            auto finish = [&]() {
                WGMMA_WAIT_GROUP(0);
#pragma unroll
                for (int i = 0; i < BM; ++i) WGMMA_REG_FENCE(acc[i]);
            };
            wait_stage(0);
            constexpr int last = Fragments - 1;
            constexpr int first = 0;
            read_b(first, 0);
            read_bs(first, 0);
            decode(q, r, scale);
            auto consume = [&](int p, int stage) {
#pragma unroll
                for (int f = 0; f < Fragments; ++f) {
                    if (f == last && p + 1 < Panels) wait_stage(p + 1);
                    // 末面板的最后一个 K32 无后继, 不访问已归还的槽.
                    const bool prefetch = f != last || p + 1 < Panels;
                    const int next_stage = f == last ? (stage + 1) % Stages : stage;
                    const int next = (f + 1) % Fragments;
                    if (prefetch) read_b(next_stage, next);
                    if (prefetch) read_bs(next_stage, next);
                    issue(stage, f);
                    finish();
                    if (prefetch) decode(q, r, scale);
                }
                MBARRIER_ARRIVE(empty(stage));
            };
            constexpr int count = Panels;
            for (int p = 0; p < count / Stages * Stages; p += Stages) {
#pragma unroll 1
                for (int s = 0; s < Stages; ++s) consume(p + s, s);
            }
            for (int s = 0; s < count % Stages; ++s) consume(count / Stages * Stages + s, s);
            MBARRIER_WAIT(full(Stages), round & 1);
            // 解码的 E4M3 幅值带 2^-6, 在 FP32 中合并行尺度和整张量尺度.
            const float *ld_smem_AS = reinterpret_cast<const float *>(smem + 1536);
            const float tensor_scale = 64.f * ld_smem_AS[BM];
            float factors[BM / 8];
#pragma unroll
            for (int i = 0; i < BM / 8; ++i) {
                const int ld_smem_AS_r = i * 8 + lane % 4 * 2 + lane / 4 % 2;
                factors[i] = ld_smem_AS[ld_smem_AS_r] * tensor_scale;
            }
            half *out = reinterpret_cast<half *>(smem + OutputOffset);
            // 每线程 32 对 FP16, C 以 64 列为一个共享面板.
#pragma unroll
            for (int i = 0; i < BM / 8; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int ld_reg_C_r = i * 4;
                    const int ld_reg_C_c = j / 2 * (BM / 2) + j % 2 * 2;
                    const float x = acc[ld_reg_C_r + ld_reg_C_c];
                    const float y = acc[ld_reg_C_r + ld_reg_C_c + 1];
                    // RS 产生 C 的转置. lane 与 lane^4 交换一个值, 得到同一行的相邻输出.
                    const bool odd = lane & 4;
                    const float cross = __shfl_xor_sync(0xffffffffu, odd ? x : y, 4);
                    const float left = odd ? cross : x, right = odd ? y : cross;
                    const int st_smem_C_r = i * 8 + lane % 4 * 2 + lane / 4 % 2;
                    const int c = warp * 32 + j * 8 + lane / 8 * 2;
                    const int st_smem_C_c = (c % 64) ^ ((st_smem_C_r % 8) * 8);
                    half *st_smem_C = out + (c / 64 * BM + st_smem_C_r) * 64 + st_smem_C_c;
                    const float a0 = left * factors[i], a1 = right * factors[i];
                    const half2 pair = __floats2half2_rn(a0, a1);
                    *reinterpret_cast<half2 *>(st_smem_C) = pair;
                }
            }
            BAR_SYNC(1, MathThreads);
            constexpr int elems_C = BM * BN / MathThreads;
#pragma unroll
            for (int i = 0; i < elems_C; i += 8) {
                const int idx = tid * 8 + i * MathThreads;
                const int ld_smem_C_r = idx / BN;
                const int st_gmem_C_r = pos.x + ld_smem_C_r;
                const int st_gmem_C_c = pos.y + idx % BN;
                const int ld_smem_C_c = idx % 64 ^ ((ld_smem_C_r % 8) * 8);
                const half *ld_smem_C = out + ((idx % BN) / 64 * BM + ld_smem_C_r) * 64 + ld_smem_C_c;
                *reinterpret_cast<uint4 *>(C + st_gmem_C_r * N + st_gmem_C_c) = *reinterpret_cast<const uint4 *>(ld_smem_C);
            }
            BAR_SYNC(1, MathThreads);
            MBARRIER_ARRIVE(empty(Stages));
        }
    }
    __syncthreads();
}

int main(int argc, char **argv) {
    constexpr int grid = 2048;
    return benchmark(argc, argv, grid, Threads, Smem, [](auto a, auto b, auto c, auto as, auto bs, auto bs2) {
        CHECK(cudaFuncSetAttribute(gemm_w4a8_ws, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem));
        return [=]() {
            gemm_w4a8_ws<<<grid, Threads, Smem>>>(reinterpret_cast<const unsigned char *>(a), b, c, as, bs, bs2);
            CHECK(cudaGetLastError());
        };
    });
}
