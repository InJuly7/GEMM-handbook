// SPDX-License-Identifier: GPL-3.0-only
// 思路来源: LeetCUDA 8cf84d6 (../shared/experiments/register_reuse.hpp) + Humming 2c3631b, M/N/K = 4096/8192/8192.
// flat_weight | mainline=- | baseline=linear_warp | direction=layout-transform | change=按 8 个 half 一组预排 B, 同步调整片段加载.
#pragma once
#include "../shared/instructions.hpp"
// persistent | mainline=- | baseline=flat_weight | direction=persistent-scheduling | change=156 个常驻 CTA 循环取块.
// 默认 M=4096, N=8192, K=8192. 输入 A[M,K], B[K,N], 输出 C[M,N], 均为行主序 FP16.
// 启动前将 B 按 [K/8,N,8] 预排. grid 为 2048 个 CTA 或常驻 156 个 CTA.
// block(256,1,1) = 8 warps, 每 CTA 处理 128x128x32.
// warp = threadIdx.x / 32, lane = threadIdx.x % 32. 2x4 个 warp 沿 MxN 各算 64x32.
// 每 warp 用 m16n8k16 MMA, 每线程累加 64 个 FP16 值.
// selected<<<repeat_tiles ? 156 : 2048, 256, Smem>>>(a, b, c, M, N, K);
template <bool Persistent>
__global__ void __launch_bounds__(256)
    hgemm_flat_weight(const half *__restrict__ A, const half *__restrict__ B, half *__restrict__ C, int M, int N, int K) {
    constexpr int MMA_M = 16, MMA_N = 8, MMA_K = 16, MMA_TILE_M = 2, MMA_TILE_N = 4;
    constexpr int WARP_TILE_M = 4, WARP_TILE_N = 4, WARP_TILE_K = 2, A_PAD = 0, B_PAD = 8, K_STAGE = 3;
    constexpr bool WARP_SWIZZLE = false;
    // prefetch_256 | mainline=- | baseline=persistent | direction=cache-policy | change=COPY_TILE 的 L2 预取提示从 128 B 改为 256 B.
    for (int tile = blockIdx.x; tile < 2048; tile += gridDim.x) {
        const int bx = tile % 64, by = tile / 64;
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

        int load_smem_a_m = tid / 2;                 // row 0~127
        int load_smem_a_k = (tid % 2 == 0) ? 0 : 8;  // col 0,8
        // Humming flat weight is [K/8, N, 8]. Each thread copies a complete K=8 segment.
        int load_smem_b_k = (tid / 128) * 8;
        int load_smem_b_n = tid % 128;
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
            int load_gmem_b_addr = load_gmem_b_k * N + load_gmem_b_n * 8;

            uint32_t load_smem_a_ptr =
                (smem_a_base_ptr +
                 (k * s_a_stage_offset + load_smem_a_m * (BK + A_PAD) + swizzle_permuted_A_j<MMA_K>(load_smem_a_m, load_smem_a_k)) * sizeof(half));
            COPY_TILE(load_smem_a_ptr, &A[load_gmem_a_addr], 16);  // MMA_K 0
            uint32_t load_smem_a_mma_k_ptr =
                (smem_a_base_ptr + s_a_mma_k_store_offset * sizeof(half) +
                 (k * s_a_stage_offset + load_smem_a_m * (BK + A_PAD) + swizzle_permuted_A_j<MMA_K>(load_smem_a_m, load_smem_a_k)) * sizeof(half));
            COPY_TILE(load_smem_a_mma_k_ptr, &A[load_gmem_a_addr + 16],
                      16);  // MMA_K 1

            uint32_t load_smem_b_ptr = (smem_b_base_ptr + (k * s_b_stage_offset + load_smem_b_k * (BN + B_PAD) + load_smem_b_n * 8) * sizeof(half));
            COPY_TILE(load_smem_b_ptr, &B[load_gmem_b_addr], 16);

            int load_gmem_b_k_mma_k = k * BK * WARP_TILE_K + MMA_K + load_smem_b_k;
            int load_gmem_b_addr_mma_k = load_gmem_b_k_mma_k * N + load_gmem_b_n * 8;
            uint32_t load_smem_b_mma_k_ptr = (smem_b_base_ptr + s_b_mma_k_store_offset * sizeof(half) +
                                              (k * s_b_stage_offset + load_smem_b_k * (BN + B_PAD) + load_smem_b_n * 8) * sizeof(half));
            COPY_TILE(load_smem_b_mma_k_ptr, &B[load_gmem_b_addr_mma_k], 16);

            CP_ASYNC_COMMIT_GROUP();
        }

        CP_ASYNC_WAIT_GROUP(K_STAGE - 2);  // s2->0, s3->1, s4->2
        __syncthreads();

        uint32_t RA[2][WARP_TILE_M][4];
        uint32_t RB[2][WARP_TILE_N][2];

        int reg_store_idx = 0;
        int reg_load_idx = 1;

        {
// ldmatrix for s_a, ldmatrix for K-contiguous B.
// smem -> reg buffers 0, first MMA_K, 0~15
#pragma unroll
            for (int i = 0; i < WARP_TILE_M; ++i) {
                int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
                int lane_smem_a_m = warp_smem_a_m + lane_id % 16;  // 0~15
                int lane_smem_a_k = (lane_id / 16) * 8;            // 0,8
                uint32_t lane_smem_a_ptr = (smem_a_base_ptr + (0 * s_a_stage_offset + lane_smem_a_m * (BK + A_PAD) +
                                                               swizzle_permuted_A_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) *
                                                                  sizeof(half));
                LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1], RA[reg_store_idx][i][2], RA[reg_store_idx][i][3], lane_smem_a_ptr);
            }

#pragma unroll
            for (int j = 0; j < WARP_TILE_N; ++j) {
                int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
                int lane_smem_b_k = lane_id & 8;
                int lane_smem_b_n = (warp_smem_b_n + lane_id % 8) * 8;
                uint32_t lane_smem_b_ptr = (smem_b_base_ptr + (0 * s_b_stage_offset + lane_smem_b_k * (BN + B_PAD) + lane_smem_b_n) * sizeof(half));
                LDMATRIX_X2(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1], lane_smem_b_ptr);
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
            int load_gmem_b_addr = load_gmem_b_k * N + load_gmem_b_n * 8;

            uint32_t load_smem_a_ptr = (smem_a_base_ptr + (smem_sel_next * s_a_stage_offset + load_smem_a_m * (BK + A_PAD) +
                                                           swizzle_permuted_A_j<MMA_K>(load_smem_a_m, load_smem_a_k)) *
                                                              sizeof(half));
            COPY_TILE(load_smem_a_ptr, &A[load_gmem_a_addr], 16);  // MMA_K 0
            uint32_t load_smem_a_mma_k_ptr =
                (smem_a_base_ptr + s_a_mma_k_store_offset * sizeof(half) +
                 (smem_sel_next * s_a_stage_offset + load_smem_a_m * (BK + A_PAD) + swizzle_permuted_A_j<MMA_K>(load_smem_a_m, load_smem_a_k)) *
                     sizeof(half));
            COPY_TILE(load_smem_a_mma_k_ptr, &A[load_gmem_a_addr + 16],
                      16);  // MMA_K 1

            uint32_t load_smem_b_ptr =
                (smem_b_base_ptr + (smem_sel_next * s_b_stage_offset + load_smem_b_k * (BN + B_PAD) + load_smem_b_n * 8) * sizeof(half));
            COPY_TILE(load_smem_b_ptr, &B[load_gmem_b_addr], 16);

            int load_gmem_b_k_mma_k = k * BK * WARP_TILE_K + MMA_K + load_smem_b_k;
            int load_gmem_b_addr_mma_k = load_gmem_b_k_mma_k * N + load_gmem_b_n * 8;
            uint32_t load_smem_b_mma_k_ptr = (smem_b_base_ptr + s_b_mma_k_store_offset * sizeof(half) +
                                              (smem_sel_next * s_b_stage_offset + load_smem_b_k * (BN + B_PAD) + load_smem_b_n * 8) * sizeof(half));
            COPY_TILE(load_smem_b_mma_k_ptr, &B[load_gmem_b_addr_mma_k], 16);
            CP_ASYNC_COMMIT_GROUP();

// ldmatrix for s_a, ldmatrix for K-contiguous B.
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
                int lane_smem_b_k = lane_id & 8;
                int lane_smem_b_n = (warp_smem_b_n + lane_id % 8) * 8;
                uint32_t lane_smem_b_ptr = (smem_b_base_ptr + s_b_mma_k_store_offset * sizeof(half) +
                                            (smem_sel * s_b_stage_offset + lane_smem_b_k * (BN + B_PAD) + lane_smem_b_n) * sizeof(half));
                LDMATRIX_X2(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1], lane_smem_b_ptr);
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
                int lane_smem_b_k = lane_id & 8;
                int lane_smem_b_n = (warp_smem_b_n + lane_id % 8) * 8;
                uint32_t lane_smem_b_ptr =
                    (smem_b_base_ptr + (smem_sel_reg * s_b_stage_offset + lane_smem_b_k * (BN + B_PAD) + lane_smem_b_n) * sizeof(half));
                LDMATRIX_X2(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1], lane_smem_b_ptr);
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
// ldmatrix for s_a, ldmatrix for K-contiguous B.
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
                    int lane_smem_b_k = lane_id & 8;
                    int lane_smem_b_n = (warp_smem_b_n + lane_id % 8) * 8;
                    uint32_t lane_smem_b_ptr = (smem_b_base_ptr + s_b_mma_k_store_offset * sizeof(half) +
                                                (stage_sel * s_b_stage_offset + lane_smem_b_k * (BN + B_PAD) + lane_smem_b_n) * sizeof(half));
                    LDMATRIX_X2(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1], lane_smem_b_ptr);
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
                    int lane_smem_b_k = lane_id & 8;
                    int lane_smem_b_n = (warp_smem_b_n + lane_id % 8) * 8;
                    uint32_t lane_smem_b_ptr =
                        (smem_b_base_ptr + (stage_sel_reg * s_b_stage_offset + lane_smem_b_k * (BN + B_PAD) + lane_smem_b_n) * sizeof(half));
                    LDMATRIX_X2(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1], lane_smem_b_ptr);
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
        if constexpr (!Persistent) break;
        __syncthreads();  // protect the shared stages across tiles
    }
}
