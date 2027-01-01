// SPDX-License-Identifier: GPL-3.0-only
// l_ref | mainline=- | baseline=- | direction=reference | change=未经算法改动的 LeetCUDA 原始特化
// 思路来源: LeetCUDA 8cf84d6 · hgemm_mma_stage_swizzle.cu · SM90a · CUDA 12.8
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a l_ref.cu -lcublas -o bench && ./bench

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define WARP_SIZE 32
#define HOST_DEVICE_INLINE __device__ __host__ inline
#define LDST128BITS(value) (reinterpret_cast<float4 *>(&(value))[0])
// gmem -> smem
#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;\n" ::)
#define CP_ASYNC_WAIT_GROUP(n) asm volatile("cp.async.wait_group %0;\n" ::"n"(n))
#define CP_ASYNC_CA(dst, src, bytes) asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(bytes))
#define CP_ASYNC_CG(dst, src, bytes) asm volatile("cp.async.cg.shared.global [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(bytes))
#define CP_ASYNC_CG_L2_128B(dst, src, bytes) asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(bytes))
#define LDMATRIX_X4(R0, R1, R2, R3, addr) \
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3) : "r"(addr))
#define LDMATRIX_X2_T(R0, R1, addr) asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(R0), "=r"(R1) : "r"(addr))
// mma m16n8k16
#define HMMA16816(RD0, RD1, RA0, RA1, RA2, RA3, RB0, RB1, RC0, RC1)             \
    asm volatile(                                                               \
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, " \
        "%4, %5}, {%6, %7}, {%8, %9};\n"                                        \
        : "=r"(RD0), "=r"(RD1)                                                  \
        : "r"(RA0), "r"(RA1), "r"(RA2), "r"(RA3), "r"(RB0), "r"(RB1), "r"(RC0), "r"(RC1))

HOST_DEVICE_INLINE
int div_ceil(int a, int b) { return (a % b != 0) ? (a / b + 1) : (a / b); }

// i: row index; j: col index.
// e.g kColStride = 16, kStep = 8 -> load 8 half as 128 bits memory issue.
template <const int kColStride = 16, const int kStep = 8>
static __device__ __forceinline__ int swizzle_permuted_j(int i, int j) {
    // for col_stride > 16, we have to permute it using col major ZigZag order.
    // e.g, A smem logical layout [Br,d]=[Br,64] -> store layout [4][Br][16].
    static_assert(kColStride <= 16, "kColStride must <= 16");
    // swizzle: ((int(j / kStep) ^ int(i / 4)) % int(kColStride / kStep)) * kStep;
    static_assert(kStep == 4 || kStep == 8, "kStep must be 8 or 4.");
    static_assert(kColStride % kStep == 0, "kColStride must be multiple of kStep.");
    if constexpr (kStep == 8) {
        return (((j >> 3) ^ (i >> 2)) % (kColStride >> 3)) << 3;
    } else {
        static_assert(kStep == 4);
        return (((j >> 2) ^ (i >> 2)) % (kColStride >> 2)) << 2;
    }
}

// i: row index; j: col index
template <const int kMmaAtomK = 16>
static __device__ __forceinline__ int swizzle_permuted_A_j(int i, int j) {
    // -------------------
    // -col 0~16, step 8--
    // -------------------
    // | row 0  | (0, 8) |
    // | row 1  | (0, 8) |
    // | row 2  | (0, 8) |
    // | row 3  | (0, 8) |
    // -------------------
    // | row 4  | (8, 0) |
    // | row 5  | (8, 0) |
    // | row 6  | (8, 0) |
    // | row 7  | (8, 0) |
    // -------------------
    // | row 8  | (0, 8) |
    // | row 9  | (0, 8) |
    // | row 10 | (0, 8) |
    // | row 11 | (0, 8) |
    // -------------------
    // | row 12 | (8, 0) |
    // | row 13 | (8, 0) |
    // | row 14 | (8, 0) |
    // | row 15 | (8, 0) |
    // -------------------
    return swizzle_permuted_j<kMmaAtomK, 8>(i, j);
}

// In order to reduce bank conflicts, we will save the K(16x2=32)
// dimension by half according to the stage dimension. For example,
// stages=3, warp_tile_k=2, it will be saved as [3*2][BM][16].
// 128x128, mma2x4, warp4x4(64,32,32), stages, block swizzle, dsmem,
// k32 with reg double buffers
template <const int MMA_M = 16,
          const int MMA_N = 8,
          const int MMA_K = 16,
          const int MMA_TILE_M = 2,
          const int MMA_TILE_N = 4,
          const int WARP_TILE_M = 4,
          const int WARP_TILE_N = 4,
          const int WARP_TILE_K = 2,
          const int A_PAD = 0,
          const int B_PAD = 0,
          const int K_STAGE = 2,
          const bool BLOCK_SWIZZLE = true,
          const bool WARP_SWIZZLE = true>
__global__ void __launch_bounds__(256) hgemm_mma_m16n8k16_mma2x4_warp4x4x2_stages_dsmem_swizzle_kernel(const half *__restrict__ A,
                                                                                                       const half *__restrict__ B,
                                                                                                       half *__restrict__ C,
                                                                                                       int M,
                                                                                                       int N,
                                                                                                       int K) {
    // BLOCK_SWIZZLE 0/1 control use block swizzle or not.
    const int bx = ((int)BLOCK_SWIZZLE) * blockIdx.z * gridDim.x + blockIdx.x;
    const int by = blockIdx.y;
    const int NUM_K_TILES = div_ceil(K, MMA_K * WARP_TILE_K);
    constexpr int BM = MMA_M * MMA_TILE_M * WARP_TILE_M;  // 16*2*4=128
    constexpr int BN = MMA_N * MMA_TILE_N * WARP_TILE_N;  // 8*4*4=128
    constexpr int BK = MMA_K;                             // 16x2=32

    extern __shared__ half smem[];
    half *s_a = smem;
    half *s_b = smem + K_STAGE * BM * (BK + A_PAD) * WARP_TILE_K;
    constexpr int s_a_stage_offset = BM * (BK + A_PAD);  // 128x16
    constexpr int s_b_stage_offset = BK * (BN + B_PAD);  // 16x128
    constexpr int s_a_mma_k_store_offset = K_STAGE * BM * (BK + A_PAD);
    constexpr int s_b_mma_k_store_offset = K_STAGE * BK * (BN + B_PAD);

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;  // within block
    const int warp_id = tid / WARP_SIZE;                     // 0~7 warp_id within block
    const int lane_id = tid % WARP_SIZE;                     // 0~31
    const int warp_m = warp_id % 2;                          // 0,1
    const int warp_n = warp_id / 2;                          // 0,1,2,3

    int load_smem_a_m = tid / 2;                  // row 0~127
    int load_smem_a_k = (tid % 2 == 0) ? 0 : 8;   // col 0,8
    int load_smem_b_k = tid / 16;                 // row 0~15
    int load_smem_b_n = (tid % 16) * 8;           // col 0,8,16,...
    int load_gmem_a_m = by * BM + load_smem_a_m;  // global row of a and c
    int load_gmem_b_n = bx * BN + load_smem_b_n;  // global col of b and c
    if (load_gmem_a_m >= M || load_gmem_b_n >= N) return;

    uint32_t RC[WARP_TILE_M][WARP_TILE_N][2];
#pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i) {
#pragma unroll
        for (int j = 0; j < WARP_TILE_N; ++j) {
            RC[i][j][0] = 0;
            RC[i][j][1] = 0;
        }
    }

    uint32_t smem_a_base_ptr = __cvta_generic_to_shared(s_a);
    uint32_t smem_b_base_ptr = __cvta_generic_to_shared(s_b);

#pragma unroll
    for (int k = 0; k < (K_STAGE - 1); ++k) {  // 0, 1
        // k * WMMA_K, WMMA_K=16 -> (k << 4)
        int load_gmem_a_k = k * BK * WARP_TILE_K + load_smem_a_k;  // global col of a
        int load_gmem_a_addr = load_gmem_a_m * K + load_gmem_a_k;
        int load_gmem_b_k = k * BK * WARP_TILE_K + load_smem_b_k;  // global row of b
        int load_gmem_b_addr = load_gmem_b_k * N + load_gmem_b_n;

        uint32_t load_smem_a_ptr =
            (smem_a_base_ptr +
             (k * s_a_stage_offset + load_smem_a_m * (BK + A_PAD) + swizzle_permuted_A_j<MMA_K>(load_smem_a_m, load_smem_a_k)) * sizeof(half));
        CP_ASYNC_CG_L2_128B(load_smem_a_ptr, &A[load_gmem_a_addr], 16);  // MMA_K 0
        uint32_t load_smem_a_mma_k_ptr =
            (smem_a_base_ptr + s_a_mma_k_store_offset * sizeof(half) +
             (k * s_a_stage_offset + load_smem_a_m * (BK + A_PAD) + swizzle_permuted_A_j<MMA_K>(load_smem_a_m, load_smem_a_k)) * sizeof(half));
        CP_ASYNC_CG_L2_128B(load_smem_a_mma_k_ptr, &A[load_gmem_a_addr + 16],
                            16);  // MMA_K 1

        uint32_t load_smem_b_ptr = (smem_b_base_ptr + (k * s_b_stage_offset + load_smem_b_k * (BN + B_PAD) + load_smem_b_n) * sizeof(half));
        CP_ASYNC_CG_L2_128B(load_smem_b_ptr, &B[load_gmem_b_addr], 16);

        int load_gmem_b_k_mma_k = k * BK * WARP_TILE_K + MMA_K + load_smem_b_k;
        int load_gmem_b_addr_mma_k = load_gmem_b_k_mma_k * N + load_gmem_b_n;
        uint32_t load_smem_b_mma_k_ptr = (smem_b_base_ptr + s_b_mma_k_store_offset * sizeof(half) +
                                          (k * s_b_stage_offset + load_smem_b_k * (BN + B_PAD) + load_smem_b_n) * sizeof(half));
        CP_ASYNC_CG_L2_128B(load_smem_b_mma_k_ptr, &B[load_gmem_b_addr_mma_k], 16);

        CP_ASYNC_COMMIT_GROUP();
    }

    CP_ASYNC_WAIT_GROUP(K_STAGE - 2);  // s2->0, s3->1, s4->2
    __syncthreads();

    uint32_t RA[2][WARP_TILE_M][4];
    uint32_t RB[2][WARP_TILE_N][2];

    int reg_store_idx = 0;
    int reg_load_idx = 1;

    {
// ldmatrix for s_a, ldmatrix.trans for s_b.
// smem -> reg buffers 0, first MMA_K, 0~15
#pragma unroll
        for (int i = 0; i < WARP_TILE_M; ++i) {
            int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
            int lane_smem_a_m = warp_smem_a_m + lane_id % 16;  // 0~15
            int lane_smem_a_k = (lane_id / 16) * 8;            // 0,8
            uint32_t lane_smem_a_ptr =
                (smem_a_base_ptr +
                 (0 * s_a_stage_offset + lane_smem_a_m * (BK + A_PAD) + swizzle_permuted_A_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) * sizeof(half));
            LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1], RA[reg_store_idx][i][2], RA[reg_store_idx][i][3], lane_smem_a_ptr);
        }

#pragma unroll
        for (int j = 0; j < WARP_TILE_N; ++j) {
            int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
            int lane_smem_b_k = lane_id % 16;   // 0~15, 0~15
            int lane_smem_b_n = warp_smem_b_n;  // 0, MMA_N=8
            uint32_t lane_smem_b_ptr = (smem_b_base_ptr + (0 * s_b_stage_offset + lane_smem_b_k * (BN + B_PAD) + lane_smem_b_n) * sizeof(half));
            // may use .x4.trans to load 4 matrix for reg double buffers at once?
            LDMATRIX_X2_T(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1], lane_smem_b_ptr);
        }
    }

#pragma unroll
    for (int k = (K_STAGE - 1); k < NUM_K_TILES; ++k) {
        reg_store_idx ^= 1;                // 0->1
        reg_load_idx ^= 1;                 // 1->0
        int smem_sel = (k + 1) % K_STAGE;  // s3 k 2->0, k 3->1, k 4->2...
        int smem_sel_next = k % K_STAGE;   // s3 k 2->2, k 3->0, k 4->1...

        // stage gmem -> smem
        int load_gmem_a_k = k * BK * WARP_TILE_K + load_smem_a_k;  // global col of a
        int load_gmem_a_addr = load_gmem_a_m * K + load_gmem_a_k;
        int load_gmem_b_k = k * BK * WARP_TILE_K + load_smem_b_k;  // global row of b
        int load_gmem_b_addr = load_gmem_b_k * N + load_gmem_b_n;

        uint32_t load_smem_a_ptr = (smem_a_base_ptr + (smem_sel_next * s_a_stage_offset + load_smem_a_m * (BK + A_PAD) +
                                                       swizzle_permuted_A_j<MMA_K>(load_smem_a_m, load_smem_a_k)) *
                                                          sizeof(half));
        CP_ASYNC_CG_L2_128B(load_smem_a_ptr, &A[load_gmem_a_addr], 16);  // MMA_K 0
        uint32_t load_smem_a_mma_k_ptr =
            (smem_a_base_ptr + s_a_mma_k_store_offset * sizeof(half) +
             (smem_sel_next * s_a_stage_offset + load_smem_a_m * (BK + A_PAD) + swizzle_permuted_A_j<MMA_K>(load_smem_a_m, load_smem_a_k)) *
                 sizeof(half));
        CP_ASYNC_CG_L2_128B(load_smem_a_mma_k_ptr, &A[load_gmem_a_addr + 16],
                            16);  // MMA_K 1

        uint32_t load_smem_b_ptr =
            (smem_b_base_ptr + (smem_sel_next * s_b_stage_offset + load_smem_b_k * (BN + B_PAD) + load_smem_b_n) * sizeof(half));
        CP_ASYNC_CG_L2_128B(load_smem_b_ptr, &B[load_gmem_b_addr], 16);

        int load_gmem_b_k_mma_k = k * BK * WARP_TILE_K + MMA_K + load_smem_b_k;
        int load_gmem_b_addr_mma_k = load_gmem_b_k_mma_k * N + load_gmem_b_n;
        uint32_t load_smem_b_mma_k_ptr = (smem_b_base_ptr + s_b_mma_k_store_offset * sizeof(half) +
                                          (smem_sel_next * s_b_stage_offset + load_smem_b_k * (BN + B_PAD) + load_smem_b_n) * sizeof(half));
        CP_ASYNC_CG_L2_128B(load_smem_b_mma_k_ptr, &B[load_gmem_b_addr_mma_k], 16);
        CP_ASYNC_COMMIT_GROUP();

// ldmatrix for s_a, ldmatrix.trans for s_b.
// smem -> reg buffers 1, second MMA_K, 16~31
#pragma unroll
        for (int i = 0; i < WARP_TILE_M; ++i) {
            int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
            int lane_smem_a_m = warp_smem_a_m + lane_id % 16;  // 0~15
            int lane_smem_a_k = (lane_id / 16) * 8;            // 0,8
            uint32_t lane_smem_a_ptr =
                (smem_a_base_ptr + s_a_mma_k_store_offset * sizeof(half) +
                 (smem_sel * s_a_stage_offset + lane_smem_a_m * (BK + A_PAD) + swizzle_permuted_A_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) *
                     sizeof(half));
            LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1], RA[reg_store_idx][i][2], RA[reg_store_idx][i][3], lane_smem_a_ptr);
        }

#pragma unroll
        for (int j = 0; j < WARP_TILE_N; ++j) {
            int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
            int lane_smem_b_k = lane_id % 16;   // 0~15
            int lane_smem_b_n = warp_smem_b_n;  // 0, MMA_N=8
            uint32_t lane_smem_b_ptr = (smem_b_base_ptr + s_b_mma_k_store_offset * sizeof(half) +
                                        (smem_sel * s_b_stage_offset + lane_smem_b_k * (BN + B_PAD) + lane_smem_b_n) * sizeof(half));
            // may use .x4.trans to load 4 matrix for reg double buffers at once?
            LDMATRIX_X2_T(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1], lane_smem_b_ptr);
        }

// MMA compute, first MMA_K
#pragma unroll
        for (int i = 0; i < WARP_TILE_M; ++i) {
#pragma unroll
            for (int j = 0; j < WARP_TILE_N; ++j) {
                // Warp swizzle: Right -> Left -> Right -> Left
                int j_s = ((i % 2) && WARP_SWIZZLE) ? (WARP_TILE_N - j - 1) : j;
                HMMA16816(RC[i][j_s][0],
                          RC[i][j_s][1],
                          RA[reg_load_idx][i][0],
                          RA[reg_load_idx][i][1],
                          RA[reg_load_idx][i][2],
                          RA[reg_load_idx][i][3],
                          RB[reg_load_idx][j_s][0],
                          RB[reg_load_idx][j_s][1],
                          RC[i][j_s][0],
                          RC[i][j_s][1]);
            }
        }

        reg_store_idx ^= 1;  // 1 -> 0
        reg_load_idx ^= 1;   // 0 -> 1
// MMA compute, second MMA_K
#pragma unroll
        for (int i = 0; i < WARP_TILE_M; ++i) {
#pragma unroll
            for (int j = 0; j < WARP_TILE_N; ++j) {
                // Warp swizzle: Right -> Left -> Right -> Left
                int j_s = ((i % 2) && WARP_SWIZZLE) ? (WARP_TILE_N - j - 1) : j;
                HMMA16816(RC[i][j_s][0],
                          RC[i][j_s][1],
                          RA[reg_load_idx][i][0],
                          RA[reg_load_idx][i][1],
                          RA[reg_load_idx][i][2],
                          RA[reg_load_idx][i][3],
                          RB[reg_load_idx][j_s][0],
                          RB[reg_load_idx][j_s][1],
                          RC[i][j_s][0],
                          RC[i][j_s][1]);
            }
        }

        CP_ASYNC_WAIT_GROUP(K_STAGE - 2);
        __syncthreads();

        // load next k iters to reg buffers.
        // smem -> reg buffers 0, first MMA_K, 0~15
        // int smem_sel_reg = (k + 2) % K_STAGE; // vs smem_sel k=2->(0)1, k=3->(1)2
        int smem_sel_reg = (smem_sel + 1) % K_STAGE;  // vs smem_sel k=2->(0)1, k=3->(1)2
#pragma unroll
        for (int i = 0; i < WARP_TILE_M; ++i) {
            int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
            int lane_smem_a_m = warp_smem_a_m + lane_id % 16;  // 0~15
            int lane_smem_a_k = (lane_id / 16) * 8;            // 0,8
            uint32_t lane_smem_a_ptr = (smem_a_base_ptr + (smem_sel_reg * s_a_stage_offset + lane_smem_a_m * (BK + A_PAD) +
                                                           swizzle_permuted_A_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) *
                                                              sizeof(half));
            LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1], RA[reg_store_idx][i][2], RA[reg_store_idx][i][3], lane_smem_a_ptr);
        }

#pragma unroll
        for (int j = 0; j < WARP_TILE_N; ++j) {
            int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
            int lane_smem_b_k = lane_id % 16;   // 0~15, 0~15
            int lane_smem_b_n = warp_smem_b_n;  // 0, MMA_N=8
            uint32_t lane_smem_b_ptr =
                (smem_b_base_ptr + (smem_sel_reg * s_b_stage_offset + lane_smem_b_k * (BN + B_PAD) + lane_smem_b_n) * sizeof(half));
            // may use .x4.trans to load 4 matrix for reg double buffers at once?
            LDMATRIX_X2_T(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1], lane_smem_b_ptr);
        }
    }

    // make sure all memory issues ready.
    if constexpr ((K_STAGE - 2) > 0) {
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
    }

    // processing last (K_STAGE-1) k iters.
    {
#pragma unroll
        for (int k = 0; k < (K_STAGE - 1); k++) {
            reg_store_idx ^= 1;  // 0->1
            reg_load_idx ^= 1;   // 1->0

            int stage_sel = ((NUM_K_TILES - (K_STAGE - 1) + k) % K_STAGE);
// ldmatrix for s_a, ldmatrix.trans for s_b.
// smem -> reg buffers 1, second MMA_K
#pragma unroll
            for (int i = 0; i < WARP_TILE_M; ++i) {
                int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
                int lane_smem_a_m = warp_smem_a_m + lane_id % 16;  // 0~15
                int lane_smem_a_k = (lane_id / 16) * 8;            // 0,8
                uint32_t lane_smem_a_ptr =
                    (smem_a_base_ptr + s_a_mma_k_store_offset * sizeof(half) +
                     (stage_sel * s_a_stage_offset + lane_smem_a_m * (BK + A_PAD) + swizzle_permuted_A_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) *
                         sizeof(half));
                LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1], RA[reg_store_idx][i][2], RA[reg_store_idx][i][3], lane_smem_a_ptr);
            }

#pragma unroll
            for (int j = 0; j < WARP_TILE_N; ++j) {
                int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
                int lane_smem_b_k = lane_id % 16;   // 0~15
                int lane_smem_b_n = warp_smem_b_n;  // 0, MMA_N=8
                uint32_t lane_smem_b_ptr = (smem_b_base_ptr + s_b_mma_k_store_offset * sizeof(half) +
                                            (stage_sel * s_b_stage_offset + lane_smem_b_k * (BN + B_PAD) + lane_smem_b_n) * sizeof(half));
                LDMATRIX_X2_T(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1], lane_smem_b_ptr);
            }

// MMA compute, first MMA_K
#pragma unroll
            for (int i = 0; i < WARP_TILE_M; ++i) {
#pragma unroll
                for (int j = 0; j < WARP_TILE_N; ++j) {
                    // Warp swizzle: Right -> Left -> Right -> Left
                    int j_s = ((i % 2) && WARP_SWIZZLE) ? (WARP_TILE_N - j - 1) : j;
                    HMMA16816(RC[i][j_s][0],
                              RC[i][j_s][1],
                              RA[reg_load_idx][i][0],
                              RA[reg_load_idx][i][1],
                              RA[reg_load_idx][i][2],
                              RA[reg_load_idx][i][3],
                              RB[reg_load_idx][j_s][0],
                              RB[reg_load_idx][j_s][1],
                              RC[i][j_s][0],
                              RC[i][j_s][1]);
                }
            }

            reg_store_idx ^= 1;  // 1 -> 0
            reg_load_idx ^= 1;   // 0 -> 1

// MMA compute, second MMA_K
#pragma unroll
            for (int i = 0; i < WARP_TILE_M; ++i) {
#pragma unroll
                for (int j = 0; j < WARP_TILE_N; ++j) {
                    // Warp swizzle: Right -> Left -> Right -> Left
                    int j_s = ((i % 2) && WARP_SWIZZLE) ? (WARP_TILE_N - j - 1) : j;
                    HMMA16816(RC[i][j_s][0],
                              RC[i][j_s][1],
                              RA[reg_load_idx][i][0],
                              RA[reg_load_idx][i][1],
                              RA[reg_load_idx][i][2],
                              RA[reg_load_idx][i][3],
                              RB[reg_load_idx][j_s][0],
                              RB[reg_load_idx][j_s][1],
                              RC[i][j_s][0],
                              RC[i][j_s][1]);
                }
            }

            // load next k iters to reg buffers.
            // smem -> reg buffers 0, first MMA_K, 0~15
            // int stage_sel_reg = ((NUM_K_TILES - K_STAGE + k) % K_STAGE);
            int stage_sel_reg = (stage_sel + 1) % K_STAGE;
#pragma unroll
            for (int i = 0; i < WARP_TILE_M; ++i) {
                int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
                int lane_smem_a_m = warp_smem_a_m + lane_id % 16;  // 0~15
                int lane_smem_a_k = (lane_id / 16) * 8;            // 0,8
                uint32_t lane_smem_a_ptr = (smem_a_base_ptr + (stage_sel_reg * s_a_stage_offset + lane_smem_a_m * (BK + A_PAD) +
                                                               swizzle_permuted_A_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) *
                                                                  sizeof(half));
                LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1], RA[reg_store_idx][i][2], RA[reg_store_idx][i][3], lane_smem_a_ptr);
            }

#pragma unroll
            for (int j = 0; j < WARP_TILE_N; ++j) {
                int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
                int lane_smem_b_k = lane_id % 16;   // 0~15, 0~15
                int lane_smem_b_n = warp_smem_b_n;  // 0, MMA_N=8
                uint32_t lane_smem_b_ptr =
                    (smem_b_base_ptr + (stage_sel_reg * s_b_stage_offset + lane_smem_b_k * (BN + B_PAD) + lane_smem_b_n) * sizeof(half));
                LDMATRIX_X2_T(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1], lane_smem_b_ptr);
            }
        }
    }

    // collective store with reg reuse & warp shuffle
    for (int i = 0; i < WARP_TILE_M; ++i) {
// reuse RA[2][4][4] reg here, this may boost 0.3~0.5 TFLOPS up.
// may not put 'if' in N loop, it will crash the 'pragma unroll' hint ?
#pragma unroll
        for (int j = 0; j < WARP_TILE_N; ++j) {
            // How to use LDST128BITS here? __shfl_sync -> lane 0 -> store 8 half.
            // thus, we only need 8 memory issues with 128 bits after shfl_sync.
            RA[0][j][0] = RC[i][j][0];
            RA[1][j][0] = RC[i][j][1];
            RA[0][j][1] = __shfl_sync((0xffffffff), RC[i][j][0], lane_id + 1);
            RA[0][j][2] = __shfl_sync((0xffffffff), RC[i][j][0], lane_id + 2);
            RA[0][j][3] = __shfl_sync((0xffffffff), RC[i][j][0], lane_id + 3);
            RA[1][j][1] = __shfl_sync((0xffffffff), RC[i][j][1], lane_id + 1);
            RA[1][j][2] = __shfl_sync((0xffffffff), RC[i][j][1], lane_id + 2);
            RA[1][j][3] = __shfl_sync((0xffffffff), RC[i][j][1], lane_id + 3);
        }

        if (lane_id % 4 == 0) {
            int store_warp_smem_c_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
            int store_lane_gmem_c_m = by * BM + store_warp_smem_c_m + lane_id / 4;
#pragma unroll
            for (int j = 0; j < WARP_TILE_N; ++j) {
                int store_warp_smem_c_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
                int store_lane_gmem_c_n = bx * BN + store_warp_smem_c_n;
                int store_gmem_c_addr_0 = store_lane_gmem_c_m * N + store_lane_gmem_c_n;
                int store_gmem_c_addr_1 = (store_lane_gmem_c_m + 8) * N + store_lane_gmem_c_n;
                LDST128BITS(C[store_gmem_c_addr_0]) = LDST128BITS(RA[0][j][0]);
                LDST128BITS(C[store_gmem_c_addr_1]) = LDST128BITS(RA[1][j][0]);
            }
        }
    }
}
constexpr auto gemm = hgemm_mma_m16n8k16_mma2x4_warp4x4x2_stages_dsmem_swizzle_kernel<16, 8, 16, 2, 4, 4, 4, 2, 0, 8, 3, true, true>;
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
