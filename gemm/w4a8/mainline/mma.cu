// SPDX-License-Identifier: Apache-2.0
// mma / s00_mma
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

#pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            unsigned packed = 0;
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned m = (w >> (16 * h + 4 * j)) & 7u;

                // E2M1 subnormals use exponent zero. Apply the internal factor 2^(e-6).
                const float mag = m < 2 ? 0.5f * m : __uint_as_float(((m >> 1) + 126u) << 23 | ((m & 1u) << 22));
                const float scale = __uint_as_float((121u + e) << 23);
                const unsigned byte = __nv_cvt_float_to_fp8(mag * scale, __NV_SATFINITE, __NV_E4M3);

                packed |= byte << (8 * j);
            }
            const unsigned st_reg_R_c = 2 * ld_reg_Q_c + h;
            r[st_reg_R_c] = packed | (((h == 0) ? w << 4 : w) & 0x80808080u);
        }
    }
}

#define LDMATRIX_X4(a, ptr)                                                       \
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 { %0,%1,%2,%3}, [%4];" \
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])                 \
                 : "r"(unsigned(__cvta_generic_to_shared(ptr))))
#define MMA_M16N8K32_F32E4M3E4M3(d, a, b)                                                                                        \
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 { %0,%1,%2,%3}, { %4,%5,%6,%7}, { %8,%9}, { %0,%1,%2,%3};" \
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])                                                                \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]))

constexpr int BM = 64, BN = 256, BK = 128, Stages = 2;
constexpr int Threads = 256, MathThreads = 256, LoadThreads = 256;
constexpr int StageBytes = 0 + BM * BK + BN * BK / 2 + BN * BK / 32;
constexpr int OutputOffset = 1024 + (Stages)*StageBytes;
constexpr int Smem = OutputOffset + BM * BN * sizeof(half);
static_assert(Smem == 84992 && Smem <= 227 * 1024);

// A[M,K] E4M3, B[N,K] E2M1 (每 32 个 K 一组), FP32 累加, C[M,N] FP16.
// M=4096, N=K=8192. AS[M] 和 BS2[1] 为 FP32, BS[K/32,N] 为指数. B 按 K32 面板预排.
// CTA 64x256x128, 2 级. grid(2048), block(256). 全体线程搬运并计算.
// 每个 warp 计算 64x32, ldmatrix 读取 A. 每个计算线程写 64 个 FP16.
// gemm_w4a8_mma<<<grid,Threads,Smem>>>(reinterpret_cast<const unsigned char *>(a), b, c, as, bs, bs2);
__global__ void __launch_bounds__(Threads, 1)
    gemm_w4a8_mma(const unsigned char *A, const unsigned *B, half *C, const float *AS, const unsigned char *BS, const float *BS2) {
    extern __shared__ __align__(1024) unsigned char smem[];
    const int tid = threadIdx.x;
    constexpr int Panels = K / BK;
    constexpr int Fragments = BK / 32;
    auto panel = [&](int stage) { return smem + 1024 + stage * StageBytes; };
    auto load_stage = [&](int row, int col, int k, int stage) {
        const int loader = tid;
        auto *dst = panel(stage);
        // A 每线程 2x16 个 E4M3, 逻辑列按行号低三位做 XOR.
        constexpr int elems_A = (BM * BK + LoadThreads - 1) / LoadThreads;
#pragma unroll
        for (int i = 0; i < elems_A; i += 16) {
            const int offset = loader * 16 + i * LoadThreads;
            const int st_smem_A_r = offset / BK;
            const int ld_gmem_A_r = row + st_smem_A_r;
            const int ld_gmem_A_c = k + offset % BK;
            const int st_smem_A_c = offset % BK ^ ((st_smem_A_r % 8) * 16);
            *reinterpret_cast<uint4 *>(dst + st_smem_A_r * BK + st_smem_A_c) = *reinterpret_cast<const uint4 *>(A + ld_gmem_A_r * K + ld_gmem_A_c);
        }
        // B 每线程 4x32, 每次 4 字即 32 个 E2M1, 每轮跨 LoadThreads 个向量.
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
                *reinterpret_cast<uint4 *>(st_smem_B) = *reinterpret_cast<const uint4 *>(ld_gmem_B);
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
                    *reinterpret_cast<uint4 *>(st_smem_BS) = *reinterpret_cast<const uint4 *>(ld_gmem_BS);
                }
            }
        }
    };
    auto load_scales = [&](int row) {
        // 前 16 个搬运线程各取 4 个行尺度, 线程 0 还取 1 个全局尺度.
        const int loader = tid;
        float *st_smem_AS = reinterpret_cast<float *>(smem + 512);
        const int st_smem_AS_r = loader * 4;
        const int ld_gmem_AS_r = row + st_smem_AS_r;
        if (st_smem_AS_r < BM && ld_gmem_AS_r < M) {
            *reinterpret_cast<float4 *>(st_smem_AS + st_smem_AS_r) = *reinterpret_cast<const float4 *>(AS + ld_gmem_AS_r);
        }
        if (!loader) st_smem_AS[BM] = BS2[0];
    };
    constexpr int Rows = (M + BM - 1) / BM, Cols = N / BN;
    auto tile_coords = [](int tile) { return make_int2(tile / Cols * BM, tile % Cols * BN); };
    // 每线程每个 K32 从共享内存读 4 字 B 和 1 字 BS, 展开成 8 个 E4M3x4.
    const int warp = tid / 32, lane = tid % 32;
    const int ld_smem_B_c = (warp * 32 + lane) * 4;
    const int ld_smem_BS_c = (warp / 2) * 64 + (lane / 4) * 8 + (warp % 2) * 4;
    for (int tile = blockIdx.x; tile < Rows * Cols; tile += gridDim.x) {
        const int2 pos = tile_coords(tile);
        auto produce = [&](int p) {
            if (p < Panels) load_stage(pos.x, pos.y, p * BK, p % Stages);
        };
#pragma unroll
        for (int p = 0; p < Stages - 1; ++p) produce(p);
        auto wait_stage = [&](int p) { __syncthreads(); };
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
        unsigned a[2][BM / 16][4];
        auto read_a = [&](int stage, int frag) {
        // 每 8 个 lane 提供一个 8x16 B 子块的地址. 每线程接收 4 字.
#pragma unroll
            for (int st_reg_A_r = 0; st_reg_A_r < BM / 16; ++st_reg_A_r) {
                const int ld_smem_A_r = st_reg_A_r * 16 + lane % 16;
                const int ld_smem_A_c = (frag * 32 + lane / 16 * 16) ^ ((ld_smem_A_r % 8) * 16);
                LDMATRIX_X4(a[frag % 2][st_reg_A_r], panel(stage) + ld_smem_A_r * BK + ld_smem_A_c);
            }
        };
        wait_stage(0);
        constexpr int last = Fragments - 1;
        constexpr int first = 0;
        read_b(first, 0);
        read_bs(first, 0);
        read_a(first, 0);
        decode(q, r, scale);
        auto consume = [&](int p, int stage) {
            produce(p + 1);
#pragma unroll
            for (int f = 0; f < Fragments; ++f) {
                if (f == last && p + 1 < Panels) wait_stage(p + 1);
                // 末面板的最后一个 K32 无后继, 不访问已归还的槽.
                const bool prefetch = f != last || p + 1 < Panels;
                const int next_stage = f == last ? (stage + 1) % Stages : stage;
                const int next = (f + 1) % Fragments;
                if (prefetch) read_b(next_stage, next);
                if (prefetch) read_bs(next_stage, next);
                if (prefetch) read_a(next_stage, next);
#pragma unroll
                for (int ld_reg_A_r = 0; ld_reg_A_r < BM / 16; ++ld_reg_A_r) {
#pragma unroll
                    for (int st_reg_C_c = 0; st_reg_C_c < 4; ++st_reg_C_c) {
                        const int st_reg_C_r = ld_reg_A_r;
                        const int ld_reg_R_c = st_reg_C_c * 2;
                        MMA_M16N8K32_F32E4M3E4M3((acc + st_reg_C_r * 16 + st_reg_C_c * 4), a[f % 2][ld_reg_A_r], (r + ld_reg_R_c));
                    }
                }
                if (prefetch) decode(q, r, scale);
            }
            __syncthreads();
        };
        constexpr int count = Panels;
        for (int p = 0; p < count / Stages * Stages; p += Stages) {
#pragma unroll 1
            for (int s = 0; s < Stages; ++s) consume(p + s, s);
        }
        load_scales(pos.x);
        __syncthreads();
        // 解码的 E4M3 幅值带 2^-6, 在 FP32 中合并行尺度和整张量尺度.
        const float *ld_smem_AS = reinterpret_cast<const float *>(smem + 512);
        const float tensor_scale = 64.f * ld_smem_AS[BM];
        float factors[BM / 8];
#pragma unroll
        for (int i = 0; i < BM / 8; ++i) {
            const int ld_smem_AS_r = i * 8 + lane / 4;
            factors[i] = ld_smem_AS[ld_smem_AS_r] * tensor_scale;
        }
        half *out = reinterpret_cast<half *>(smem + OutputOffset);
        // 每线程 32 对 FP16, C 以 64 列为一个共享面板.
#pragma unroll
        for (int i = 0; i < BM / 8; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ld_reg_C_r = i / 2 * 16 + i % 2 * 2;
                const int ld_reg_C_c = j * 4;
                const float left = acc[ld_reg_C_r + ld_reg_C_c], right = acc[ld_reg_C_r + ld_reg_C_c + 1];
                const int st_smem_C_r = i * 8 + lane / 4;
                const int c = warp * 32 + j * 8 + lane % 4 * 2;
                const int st_smem_C_c = (c % 64) ^ ((st_smem_C_r % 8) * 8);
                half *st_smem_C = out + (c / 64 * BM + st_smem_C_r) * 64 + st_smem_C_c;
                const float a0 = left * factors[i], a1 = right * factors[i];
                const half2 pair = __floats2half2_rn(a0, a1);
                *reinterpret_cast<half2 *>(st_smem_C) = pair;
            }
        }
        __syncthreads();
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
        __syncthreads();
    }
}

int main(int argc, char **argv) {
    constexpr int grid = 2048;
    return benchmark(argc, argv, grid, Threads, Smem, [](auto a, auto b, auto c, auto as, auto bs, auto bs2) {
        CHECK(cudaFuncSetAttribute(gemm_w4a8_mma, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem));
        return [=]() {
            gemm_w4a8_mma<<<grid, Threads, Smem>>>(reinterpret_cast<const unsigned char *>(a), b, c, as, bs, bs2);
            CHECK(cudaGetLastError());
        };
    });
}
