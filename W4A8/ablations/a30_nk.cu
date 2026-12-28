// SPDX-License-Identifier: Apache-2.0
// a30_nk | a15_sign | 取消 B 片段预排，直接读取原始 NK
// Humming 2c3631b, SM90a, CUDA 12.8.
// export H=third-party/humming/humming/include
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a --expt-relaxed-constexpr -I$H -o b W4A8/ablations/a30_nk.cu -lcublas -lcuda
// ./b mixed
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define HUMMING_DEBUG_KERNEL 0
#include <humming/datatype/base_conversion.cuh>
#define S2RMemoryLoaderB DefaultS2RMemoryLoaderB
#include <humming/memory/s2r_loader/loader_b.cuh>
#undef S2RMemoryLoaderB
// Inlined from humming/memory/s2r_loader/loader_b.cuh
template <class Ctx>
class S2RMemoryLoaderB {
   private:
    using BlockShape = typename Ctx::BlockShape;
    using WarpShape = typename Ctx::WarpShape;
    using ElementA = typename Ctx::ElementA;
    using ElementQB = typename Ctx::ElementQB;

    static constexpr uint32_t N_WARPS = Ctx::N_WARPS;
    static constexpr uint32_t K_WARPS = Ctx::K_WARPS;

    static constexpr bool kIsWarpHalfGroup = WarpShape::N == ElementA::kBits * 2;
    static constexpr bool kLoadHalfGroup = ElementQB::kBits % 2 == 0 && kIsWarpHalfGroup && !Ctx::kUsePackedKLayout;
    static constexpr uint32_t TRUE_N_WARPS = kIsWarpHalfGroup ? N_WARPS / 2 : N_WARPS;
    static constexpr uint32_t kSmemStride = BlockShape::N * Ctx::kPartMmaShapeK * ElementQB::kBits / 32 / 4 * (Ctx::kUsePackedKLayout ? 2 : 1);
    static constexpr uint32_t kNumIntsPerThread = ElementQB::kBits / (kLoadHalfGroup ? 2 : 1);
    using LoadType = typename LoadTypeChooser<kNumIntsPerThread * 4>::Type;
    static constexpr uint32_t kLoadIters = kNumIntsPerThread / (sizeof(LoadType) / 4);

    static constexpr bool kHasDynamicWarpGroup = Ctx::kUseUmma && N_WARPS > 4;
    static constexpr bool kUseCachedDefaultAddr = !kHasDynamicWarpGroup && !Ctx::kUseLdmatrixDequant && !Ctx::kUseRawWeight && !Ctx::kUseFlatWeight &&
                                                  !Ctx::kUsePackedKLayout && !Ctx::kUseWgmmaSs;
    static constexpr bool kUseCachedPackedKAddr =
        !Ctx::kUseLdmatrixDequant && !Ctx::kUseRawWeight && !Ctx::kUseFlatWeight && Ctx::kUsePackedKLayout && !Ctx::kUseWgmmaSs;

    Ctx &ctx;
    uint32_t stage0_b_addr = 0;

    CUDA_INLINE uint32_t default_thread_byte_offset() {
        uint32_t warp_id = ctx.warp_id();
        uint32_t n_warp_id = ctx.n_warp_id();
        if (kIsWarpHalfGroup) n_warp_id = n_warp_id / 2;
        uint32_t lane_id = ctx.lane_id();
        constexpr uint32_t warp_weight_blocks = MAX(WarpShape::N / (ElementA::kBits * 4), 1);
        uint32_t idx = warp_weight_blocks * 32 * n_warp_id + lane_id;
        if constexpr (K_WARPS > 1) {
            idx = TRUE_N_WARPS * 32 * warp_weight_blocks * Ctx::kWarpIters * ctx.k_warp_id() + idx;
        }
        uint32_t smem_start_idx = idx * kLoadIters;
        uint32_t elem_offset = kLoadHalfGroup ? (smem_start_idx * 2 + (warp_id % 2) * kLoadIters) : smem_start_idx;
        return elem_offset * sizeof(LoadType);
    }

   public:
    CUDA_INLINE S2RMemoryLoaderB(Ctx &ctx) : ctx(ctx) {
        if constexpr (kUseCachedDefaultAddr) {
            stage0_b_addr = ctx.smem_stage_b_addr(0) + default_thread_byte_offset();
        } else if constexpr (kUseCachedPackedKAddr) {
            uint32_t base_addr = ctx.smem_stage_b_addr(0);
            constexpr uint32_t kKChunks = WarpShape::K / 64;
            constexpr uint32_t kPlane = N_WARPS * (WarpShape::N / 16) * 32;
            uint32_t idx = ctx.n_warp_id() * (WarpShape::N / 16) * 32 + ctx.lane_id();
            if constexpr (K_WARPS > 1) {
                idx += kPlane * kKChunks * ctx.k_warp_id();
            }
            stage0_b_addr = base_addr + idx * kLoadIters * sizeof(LoadType);
        }
    }

    CUDA_INLINE
    void load_packed_k(uint32_t stage_id, uint32_t *regs_ptr, uint32_t iter_id) {
        static_assert(Ctx::kPartMmaShapeK == 32);
        static_assert(ElementA::kBits == 8);
        static_assert(Ctx::kUseWgmma);
        static_assert(Ctx::kWarpIters == WarpShape::N / 16);
        static_assert(WarpShape::K == 128);

        constexpr uint32_t kKChunks = WarpShape::K / 64;
        constexpr uint32_t kPlane = N_WARPS * (WarpShape::N / 16) * 32;
        const uint32_t base_addr = stage0_b_addr + stage_id * Ctx::kStageStride + iter_id * 32 * kLoadIters * sizeof(LoadType);
        LoadType *reg_ptr_load = reinterpret_cast<LoadType *>(regs_ptr);

        PRAGMA_UNROLL
        for (uint32_t kc = 0; kc < kKChunks; kc++) {
            PRAGMA_UNROLL
            for (uint32_t j = 0; j < kLoadIters; j++) {
                uint32_t byte_offset = (kc * kPlane * kLoadIters + j) * sizeof(LoadType);
                reg_ptr_load[kc * kLoadIters + j] = ld_shared_val<LoadType>(base_addr + byte_offset);
            }
        }
    }

    CUDA_INLINE
    void load_native(uint32_t stage_id, uint32_t *regs_ptr, uint32_t iter_id) {
        if constexpr (USE_PPU && Ctx::kUseCpAsync && !Ctx::kUseTmaB) return load_raw_aiu(stage_id, regs_ptr, iter_id);
        constexpr uint32_t kSwizzleInt4s = MIN(8u, BlockShape::K * ElementQB::kBits / 128);
        const uint32_t stage_addr = ctx.smem_stage_b_addr(stage_id);
        uint32_t smem_base = stage_addr / 128;
        uint32_t lane_id = ctx.lane_id();
        constexpr uint32_t kRowsPerLoad = USE_PPU ? 16 : 8;
        PRAGMA_UNROLL
        for (uint32_t n = 0; n < WarpShape::N / kRowsPerLoad; ++n) {
            uint32_t row = ctx.n_warp_offset() + n * kRowsPerLoad + lane_id % 8;
            if constexpr (USE_PPU) row += lane_id / 16 * 8;
            uint32_t col = (ctx.k_warp_offset() * ElementQB::kBits / 256 + iter_id) * 2 + (lane_id / 8) % 2;
            uint32_t offset = (col / kSwizzleInt4s * BlockShape::N + row) * kSwizzleInt4s + col % kSwizzleInt4s;
            uint32_t swizzled_offset = offset ^ ((smem_base + offset / 8) % kSwizzleInt4s);
            if constexpr (Ctx::kUseFlatWeight) swizzled_offset = col * BlockShape::N + row;
            ld_shared<kRowsPerLoad / 4>(stage_addr + swizzled_offset * sizeof(int4), reinterpret_cast<int4 *>(regs_ptr + n * kRowsPerLoad / 4));
        }
    }

    CUDA_INLINE
    void load_raw_aiu(uint32_t stage_id, uint32_t *regs_ptr, uint32_t iter_id) {
        constexpr uint32_t kSwizzleInt4s = MIN(8u, BlockShape::K * ElementQB::kBits / 128);
        uint32_t col = (ctx.k_warp_offset() * ElementQB::kBits / 256 + iter_id) * 2;
        const uint32_t slab_addr = ctx.smem_stage_b_addr(stage_id) + col / kSwizzleInt4s * BlockShape::N * kSwizzleInt4s * sizeof(int4);
        PRAGMA_UNROLL
        for (uint32_t n = 0; n < WarpShape::N / 16; ++n) {
            aiu_ld_shared<4>(slab_addr, regs_ptr + n * 4, BlockShape::N, ctx.n_warp_offset() + n * 16, col % kSwizzleInt4s * sizeof(int4));
        }
    }

    CUDA_INLINE
    void load_dequant(uint32_t stage_id, uint32_t *regs_ptr, uint32_t iter_id) {
        constexpr uint32_t kSwizzleInt4s = MIN(8u, BlockShape::K * ElementQB::kBits / 128);
        constexpr uint32_t kRowsPerLoad = Ctx::kUseWgmma ? 16 : 8;
        const uint32_t smem_base = ctx.smem_stage_b_addr(stage_id);
        uint32_t lane_id = ctx.lane_id();
        uint32_t col = ctx.k_warp_offset() * ElementQB::kBits / 128 + iter_id;
        uint32_t half = lane_id / kRowsPerLoad % 2;
        PRAGMA_UNROLL
        for (uint32_t n = 0; n < WarpShape::N / kRowsPerLoad; ++n) {
            uint32_t row = ctx.n_warp_offset() + n * kRowsPerLoad + lane_id % kRowsPerLoad;
            uint32_t offset = (col / kSwizzleInt4s * BlockShape::N + row) * kSwizzleInt4s + col % kSwizzleInt4s;
            offset ^= (smem_base / 128 + offset / 8) % kSwizzleInt4s;
            if constexpr (Ctx::kUseFlatWeight) offset = col * BlockShape::N + row;
            ld_shared_dequant<ElementQB::kBits, kRowsPerLoad / 4, Ctx::kUseNativeLdmatrixDequant>(smem_base + offset * 16 + half * 8,
                                                                                                  regs_ptr + n * kRowsPerLoad / 4);
        }
    }

    CUDA_INLINE
    void load(uint32_t stage_id, uint32_t *regs_ptr, uint32_t iter_id) {
        if constexpr (Ctx::kUseLdmatrixDequant) return load_dequant(stage_id, regs_ptr, iter_id);
        if constexpr (Ctx::kUseRawWeight || Ctx::kUseFlatWeight) return load_native(stage_id, regs_ptr, iter_id);
        if constexpr (Ctx::kUsePackedKLayout) return load_packed_k(stage_id, regs_ptr, iter_id);

        constexpr uint32_t warp_weight_blocks = MAX(WarpShape::N / (ElementA::kBits * 4), 1);
        constexpr uint32_t stride = kLoadHalfGroup ? (64 * kLoadIters) : (32 * kLoadIters);
        uint32_t stage_addr;
        if constexpr (kUseCachedDefaultAddr) {
            stage_addr = stage0_b_addr + stage_id * Ctx::kStageStride;
        } else {
            stage_addr = ctx.smem_stage_b_addr(stage_id) + default_thread_byte_offset();
        }
        const uint32_t base_addr = stage_addr + iter_id * kSmemStride * sizeof(int4);
        LoadType *reg_ptr_load = reinterpret_cast<LoadType *>(regs_ptr);

        PRAGMA_UNROLL
        for (uint32_t i = 0; i < warp_weight_blocks; i++) {
            PRAGMA_UNROLL
            for (uint32_t j = 0; j < kLoadIters; j++) {
                uint32_t byte_offset = (stride * i + j) * sizeof(LoadType);
                PRAGMA_UNROLL
                for (int q = 0; q < 4; ++q) {
                    unsigned n = ctx.n_warp_id() * 32 + ctx.lane_id() / 4 + q * 8;
                    unsigned pos = ctx.smem_stage_b_addr(stage_id) + iter_id * 4096 + n * 16 + ((ctx.lane_id() % 4) / 2) * 4;
                    unsigned sh = (ctx.lane_id() % 2) * 16;
                    regs_ptr[q] = ((ld_shared_val<unsigned>(pos) >> sh) & 65535u) | ((ld_shared_val<unsigned>(pos + 8) >> sh) << 16);
                }
                PRAGMA_UNROLL
                for (int q = 0; q < 4; q++) {
                    unsigned word = regs_ptr[q], z = word & 0x77777777u;
                    PRAGMA_UNROLL
                    for (int l = 0; l < 8; l++) z |= ((word >> (4 * ((l % 2) * 4 + l / 2))) & 8u) << (4 * l);
                    regs_ptr[q] = z;
                }
            }
        }
    };
};

#include <humming/datatype/base_conversion.cuh>
#define G2SMemoryLoaderB DefaultG2SMemoryLoaderB
#include <humming/memory/g2s_loader/loader_b.cuh>
#undef G2SMemoryLoaderB
// Inlined from humming/memory/g2s_loader/loader_b.cuh
template <class Ctx>
class G2SMemoryLoaderB {
   private:
    using ProblemShape = typename Ctx::ProblemShape;
    using PadShape = typename Ctx::PadShape;
    using SharedStorage = typename Ctx::SharedStorage;
    using BlockShape = typename Ctx::BlockShape;
    using ElementA = typename Ctx::ElementA;
    using ElementQB = typename Ctx::ElementQB;

    static constexpr bool kUseWarpSpec = Ctx::kUseWarpSpec;
    static constexpr bool kUseTma = Ctx::kUseTmaB;
    static constexpr bool kUseCpAsync = Ctx::kUseCpAsync;
    static constexpr bool kUseAiu = USE_PPU && kUseCpAsync && !kUseTma;
    static constexpr uint32_t kNumLoadThreads = Ctx::kNumLoadThreads;
    static constexpr uint32_t kLoadThreadOffset = Ctx::kLoadThreadOffset;
    static constexpr uint32_t kMultiCastSizeB = Ctx::kMultiCastSizeB;
    // M-grouped traversal reuses B immediately across neighboring CTAs. Avoid
    // retaining streamed weights at the expense of A's reuse across N tiles.
    static constexpr bool kEvictWeightsFirst = (Ctx::kUseUmmaSplitLoads && Ctx::kRasterGroupM > 1) || Ctx::kEvictWeightsFirst;

    static constexpr uint32_t kWeightShapeN = Ctx::kWeightShapeN;
    static constexpr uint32_t kWeightShapeK = Ctx::kWeightShapeK;
    // The scheduler retains every CTA in the last N cluster, including padding-only CTAs.
    static constexpr uint32_t kClusterShapeN = BlockShape::N * Ctx::kMultiCastSizeA * Ctx::kUmmaCtaGroupSize;
    static constexpr uint32_t kCoveredShapeN = CEIL_DIV(ProblemShape::N - PadShape::N, kClusterShapeN) * kClusterShapeN;
    static constexpr uint32_t kCoveredShapeK = Ctx::kNumKBlocks * BlockShape::K;
    static constexpr bool kNeedsBoundsCheck = kWeightShapeN < kCoveredShapeN || kWeightShapeK < kCoveredShapeK;
    static constexpr uint32_t kWeightSmemBits = SharedStorage::kWeightSmemBits;
    static constexpr uint32_t kSwizzleBytes = MIN(128u, SharedStorage::kWeightStageK *kWeightSmemBits / 8);
    static constexpr uint32_t kSwizzleK = kSwizzleBytes * 8 / kWeightSmemBits;
    static constexpr uint32_t kPackSizeK = Ctx::kUsePackedKLayout ? 64 : (256 / ElementA::kBits);
    static constexpr uint32_t kSmemStride = BlockShape::N * kPackSizeK * ElementQB::kBits / 32 / 4;
    static constexpr uint32_t kGmemStride = kWeightShapeN * kPackSizeK * ElementQB::kBits / 32 / 4;
    static constexpr uint32_t kGmemExpertStride = kWeightShapeN * kWeightShapeK * ElementQB::kBits / 32 / 4;
    static constexpr uint32_t kNumInt4s = kSmemStride * BlockShape::K / kPackSizeK;
    static constexpr bool kCanPrecomputeBounds = kUseCpAsync && !kUseTma && !kUseAiu && kNeedsBoundsCheck;
    static constexpr bool kUsePackedBounds =
        kCanPrecomputeBounds && !Ctx::kUseRawWeight && !Ctx::kUseFlatWeight && kNumLoadThreads % kSmemStride == 0;

    static constexpr uint32_t kFlatChunkRows = MIN(64u, BlockShape::N);
    static constexpr uint32_t kFlatTileInt4s = kFlatChunkRows * BlockShape::K * ElementQB::kBits / 128;
    // Each load iteration covers whole columns, and each chunk takes a whole number of iterations.
    static constexpr bool kHasAlignedFlatLoads = kNumLoadThreads % kFlatChunkRows == 0 && kFlatTileInt4s % kNumLoadThreads == 0;
    static constexpr bool kUsePrecomputedFlatBounds = kCanPrecomputeBounds && Ctx::kUseFlatWeight && kHasAlignedFlatLoads;

   public:
    Ctx &ctx;
    const CUtensorMap *tensor_map_ptr;
    const int4 *gmem_ptr_raw;
    const int4 *gmem_ptr;

    uint32_t expert_index;
    uint32_t row_offset;
    uint32_t col_offset;
    // For whole rows/chunks per load group, thread-local bounds only change on seek/advance.
    bool is_valid_n;
    int32_t remaining_k_rows;
    int32_t remaining_k_chunks;
    int32_t remaining_n_chunks;
    uint32_t cluster_rank = blockIdx.x % kMultiCastSizeB;

    CUDA_INLINE
    G2SMemoryLoaderB(Ctx &ctx) : ctx(ctx) {
        const void *ptr = ctx.params.b;
        if constexpr (kUseTma) {
            tensor_map_ptr = reinterpret_cast<const CUtensorMap *>(ptr);
        } else {
            gmem_ptr_raw = reinterpret_cast<const int4 *>(ptr);
        }
    }

    template <bool kShouldAdvance = true>
    CUDA_INLINE void load(uint32_t stage_id, void *mbar_ptr) {
        const uint32_t smem_addr = ctx.smem_stage_b_addr(stage_id);
        if constexpr (Ctx::kUseFlatWeight && !kUseTma)
            load_flat(smem_addr);
        else if constexpr (Ctx::kUseRawWeight && !kUseTma)
            load_raw(smem_addr);
        else if constexpr (kUseAiu)
            load_aiu(smem_addr);
        else if constexpr (kUseTma)
            load_tma(smem_addr, mbar_ptr);
        else
            load_legacy(smem_addr);
        if constexpr (kShouldAdvance) advance();
    }

    CUDA_INLINE
    void load_aiu(uint32_t smem_addr) {
        uint32_t warp_id = ctx.load_thread_id() / 32;
        if (warp_id == 0) {
            aiu_load_gmem_linear_3d(gmem_ptr,
                                    smem_addr,
                                    kWeightShapeK / kPackSizeK,
                                    kWeightShapeN / 32,
                                    kPackSizeK * ElementQB::kBits,
                                    row_offset,
                                    col_offset / ElementQB::kBits,
                                    0,
                                    BlockShape::K / kPackSizeK,
                                    BlockShape::N / 32,
                                    kPackSizeK * ElementQB::kBits);
        }
    }

    CUDA_INLINE
    void load_tma(uint32_t smem_addr, void *mbar_ptr) {
        if (ctx.load_thread_id() == 0) {
            if constexpr (Ctx::kUseFlatWeight) {
                constexpr uint32_t kWarpN = Ctx::kUseWgmmaSs ? Ctx::WarpShape::N : 16;
                if (cluster_rank == 0)
                    tma_load_5d<kMultiCastSizeB, kEvictWeightsFirst>(tensor_map_ptr,
                                                                     smem_addr,
                                                                     mbar_ptr,
                                                                     0,
                                                                     col_offset / kWarpN,
                                                                     0,
                                                                     row_offset * ElementQB::kBits / 128,
                                                                     expert_index);
            } else if constexpr (Ctx::kUseRawWeight) {
                constexpr uint32_t kCoordinateBits = SharedStorage::kExpandUmmaWeight ? 1 : 32 / ElementQB::kBits;
                uint32_t start_k = kCoordinateBits == 1 ? row_offset / 128 * 128 : row_offset;
                PRAGMA_UNROLL
                for (uint32_t k = 0; k < SharedStorage::kWeightStageK; k += kSwizzleK) {
                    PRAGMA_UNROLL
                    for (uint32_t n = 0; n < SharedStorage::kWeightStageN; n += 256) {
                        uint32_t byte_offset = (k / kSwizzleK * SharedStorage::kWeightStageN + n) * kSwizzleBytes;
                        if (cluster_rank == 0) {
                            if constexpr (Ctx::kNumExperts > 1)
                                tma_load_3d<kMultiCastSizeB, kEvictWeightsFirst, Ctx::kUseUmmaCooperativeTma ? 2 : 1>(tensor_map_ptr,
                                                                                                                      smem_addr + byte_offset,
                                                                                                                      mbar_ptr,
                                                                                                                      (start_k + k) / kCoordinateBits,
                                                                                                                      col_offset + n,
                                                                                                                      expert_index);
                            else
                                tma_load_2d<kMultiCastSizeB, kEvictWeightsFirst, Ctx::kUseUmmaCooperativeTma ? 2 : 1>(tensor_map_ptr,
                                                                                                                      smem_addr + byte_offset,
                                                                                                                      mbar_ptr,
                                                                                                                      (start_k + k) / kCoordinateBits,
                                                                                                                      col_offset + n);
                        }
                    }
                }
            } else if constexpr (kMultiCastSizeB == 1) {
                if constexpr (Ctx::kNumExperts > 1)
                    tma_load_4d<1, kEvictWeightsFirst, Ctx::kUseUmmaCooperativeTma ? 2 : 1>(tensor_map_ptr,
                                                                                            smem_addr,
                                                                                            mbar_ptr,
                                                                                            0,
                                                                                            col_offset,
                                                                                            row_offset,
                                                                                            expert_index);
                else
                    tma_load_3d<1, kEvictWeightsFirst, Ctx::kUseUmmaCooperativeTma ? 2 : 1>(tensor_map_ptr,
                                                                                            smem_addr,
                                                                                            mbar_ptr,
                                                                                            0,
                                                                                            col_offset,
                                                                                            row_offset);
            } else if (cluster_rank == 0) {
                if constexpr (Ctx::kNumExperts > 1)
                    tma_load_4d<kMultiCastSizeB>(tensor_map_ptr, smem_addr, mbar_ptr, 0, col_offset, row_offset, expert_index);
                else
                    tma_load_3d<kMultiCastSizeB>(tensor_map_ptr, smem_addr, mbar_ptr, 0, col_offset, row_offset);
            }
        }
    }

    CUDA_INLINE
    void prefetch_tma() {
        if constexpr (kUseTma && kMultiCastSizeB == 1) {
            if (ctx.load_thread_id() == 0) {
                if constexpr (!Ctx::kUseRawWeight && !Ctx::kUseFlatWeight) {
                    if constexpr (Ctx::kNumExperts > 1)
                        tma_prefetch_4d(tensor_map_ptr, 0, col_offset, row_offset, expert_index);
                    else
                        tma_prefetch_3d(tensor_map_ptr, 0, col_offset, row_offset);
                }
            }
        }
    }

    CUDA_INLINE static uint32_t permute_wgmma_ss_row(uint32_t row) {
        constexpr uint32_t kWarpN = Ctx::WarpShape::N;
        constexpr uint32_t kGroupN = 4 * kWarpN;
        uint32_t row_in_group = row % kGroupN;
        return row / kGroupN * kGroupN + row_in_group % kWarpN / 16 * 64 + row_in_group / kWarpN * 16 + row_in_group % 16;
    }

    CUDA_INLINE
    void load_raw(uint32_t smem_addr) {
        if constexpr (kUseAiu) return load_raw_aiu(smem_addr);
        static_assert(ElementA::kBits == ElementQB::kBits);
        constexpr uint32_t kRowInt4s = BlockShape::K * ElementQB::kBits / 128;
        constexpr uint32_t kGlobalRowInt4s = kWeightShapeK * ElementQB::kBits / 128;
        constexpr uint32_t kSwizzleInt4s = kSwizzleBytes / sizeof(int4);
        uint32_t smem_base = smem_addr / 128;
        bool is_full_n_tile = col_offset + BlockShape::N <= kWeightShapeN;
        bool is_full_k_tile = row_offset + BlockShape::K <= kWeightShapeK;
        PRAGMA_UNROLL
        for (uint32_t i = 0; i < CEIL_DIV(BlockShape::N * kRowInt4s, kNumLoadThreads); ++i) {
            uint32_t index = i * kNumLoadThreads + ctx.load_thread_id();
            uint32_t row = index / kRowInt4s;
            uint32_t col = index % kRowInt4s;
            uint32_t offset = (col / kSwizzleInt4s * BlockShape::N + row) * kSwizzleInt4s + col % kSwizzleInt4s;
            uint32_t swizzled_offset = offset ^ ((smem_base + offset / 8) % kSwizzleInt4s);
            if constexpr (kNeedsBoundsCheck) {
                bool valid_n = kWeightShapeN >= kCoveredShapeN || is_full_n_tile || col_offset + row < kWeightShapeN;
                bool valid_k = kWeightShapeK >= kCoveredShapeK || is_full_k_tile || row_offset * ElementQB::kBits / 128 + col < kGlobalRowInt4s;
                bool valid = valid_n && valid_k;
                legacy_load_zfill_pred<kUseCpAsync>(gmem_ptr + row * kGlobalRowInt4s + col,
                                                    smem_addr + swizzled_offset * sizeof(int4),
                                                    valid,
                                                    (BlockShape::N * kRowInt4s) % kNumLoadThreads == 0 || row < BlockShape::N);
            } else {
                legacy_load_pred<kUseCpAsync, int4, 0, kEvictWeightsFirst>(gmem_ptr + row * kGlobalRowInt4s + col,
                                                                           smem_addr + swizzled_offset * sizeof(int4),
                                                                           row < BlockShape::N);
            }
        }
    }

    CUDA_INLINE
    void load_flat(uint32_t smem_addr) {
        constexpr uint32_t kChunkRows = MIN(64u, BlockShape::N);
        constexpr uint32_t kTileInt4s = kChunkRows * BlockShape::K * ElementQB::kBits / 128;
        constexpr bool kHasAlignedNChunks = BlockShape::N % kChunkRows == 0 && kWeightShapeN % kChunkRows == 0;
        constexpr bool kUseChunkNBounds = kUseCpAsync && kHasAlignedNChunks;
        bool is_full_n_tile = !kUseChunkNBounds && col_offset + BlockShape::N <= kWeightShapeN;
        bool is_full_k_tile = row_offset + BlockShape::K <= kWeightShapeK;
        PRAGMA_UNROLL
        for (uint32_t i = 0; i < CEIL_DIV(kNumInt4s, kNumLoadThreads); ++i) {
            uint32_t index = i * kNumLoadThreads + ctx.load_thread_id();
            uint32_t gmem_row = index / kTileInt4s * 64 + index % kChunkRows;
            uint32_t row = gmem_row;
            uint32_t col = index % kTileInt4s / kChunkRows;
            if constexpr (Ctx::kUseWgmmaCpAsyncNPermute) row = permute_wgmma_ss_row(row);
            uint32_t offset = col * BlockShape::N + row;
            uint32_t gmem_offset = col * kWeightShapeN + gmem_row;
            if constexpr (kNeedsBoundsCheck) {
                bool valid_n;
                bool valid_k;
                if constexpr (kUsePrecomputedFlatBounds) {
                    constexpr uint32_t kChunkIters = kFlatTileInt4s / kNumLoadThreads;
                    valid_n = kWeightShapeN >= kCoveredShapeN || int32_t(i / kChunkIters * (64 / kFlatChunkRows)) < remaining_n_chunks;
                    valid_k = kWeightShapeK >= kCoveredShapeK || int32_t(i % kChunkIters * (kNumLoadThreads / kFlatChunkRows)) < remaining_k_chunks;
                } else {
                    if constexpr (kUseChunkNBounds) {
                        uint32_t chunk_index;
                        if constexpr (kTileInt4s % kNumLoadThreads == 0)
                            chunk_index = i / (kTileInt4s / kNumLoadThreads);
                        else
                            chunk_index = index / kTileInt4s;
                        valid_n =
                            kWeightShapeN >= kCoveredShapeN || col_offset / kChunkRows + chunk_index * (64 / kChunkRows) < kWeightShapeN / kChunkRows;
                    } else {
                        valid_n = kWeightShapeN >= kCoveredShapeN || is_full_n_tile || col_offset + gmem_row < kWeightShapeN;
                    }
                    valid_k = kWeightShapeK >= kCoveredShapeK || is_full_k_tile ||
                              row_offset * ElementQB::kBits / 128 + col < kWeightShapeK * ElementQB::kBits / 128;
                }
                bool valid = valid_n && valid_k;
                legacy_load_zfill_pred<kUseCpAsync>(gmem_ptr + gmem_offset,
                                                    smem_addr + offset * sizeof(int4),
                                                    valid,
                                                    kNumInt4s % kNumLoadThreads == 0 || index < kNumInt4s);
            } else {
                legacy_load_pred<kUseCpAsync, int4, 0, kEvictWeightsFirst>(gmem_ptr + gmem_offset,
                                                                           smem_addr + offset * sizeof(int4),
                                                                           index < kNumInt4s);
            }
        }
    }

    CUDA_INLINE
    void load_raw_aiu(uint32_t smem_addr) {
        const uint32_t warp_id = ctx.load_thread_id() / 32;
        uint64_t expert_offset = uint64_t(expert_index) * kWeightShapeN * kWeightShapeK * ElementQB::kBits / 128;
        // AIU pads at descriptor boundaries, so each expert needs its own base and dimensions.
        PRAGMA_UNROLL
        for (uint32_t slab = warp_id; slab < CEIL_DIV(BlockShape::K, kSwizzleK); slab += kNumLoadThreads / 32) {
            aiu_load_gmem<ElementQB::kBits>(gmem_ptr_raw + expert_offset,
                                            smem_addr + slab * BlockShape::N * kSwizzleBytes,
                                            kWeightShapeN,
                                            kWeightShapeK,
                                            col_offset,
                                            row_offset + slab * kSwizzleK,
                                            BlockShape::N,
                                            kSwizzleK);
        }
    }

    CUDA_INLINE
    void load_legacy(uint32_t smem_addr) {
        if constexpr (kUsePackedBounds) {
            constexpr uint32_t kRowsPerIteration = kNumLoadThreads / kSmemStride;
            uint32_t thread_id = ctx.load_thread_id();
            const int4 *thread_gmem = gmem_ptr + (thread_id / kSmemStride) * kGmemStride + thread_id % kSmemStride;
            PRAGMA_UNROLL
            for (uint32_t i = 0; i < CEIL_DIV(kNumInt4s, kNumLoadThreads); ++i) {
                uint32_t index = i * kNumLoadThreads + thread_id;
                bool valid_k = kWeightShapeK >= kCoveredShapeK || int32_t(i * kRowsPerIteration) < remaining_k_rows;
                legacy_load_zfill_pred<kUseCpAsync>(thread_gmem + i * kRowsPerIteration * kGmemStride,
                                                    smem_addr + index * sizeof(int4),
                                                    is_valid_n && valid_k,
                                                    kNumInt4s % kNumLoadThreads == 0 || index < kNumInt4s);
            }
        } else if constexpr (kNeedsBoundsCheck) {
            bool is_full_n_tile = col_offset * kPackSizeK / 4 + kSmemStride <= kGmemStride;
            bool is_full_k_tile = row_offset + BlockShape::K / kPackSizeK <= kWeightShapeK / kPackSizeK;
            PRAGMA_UNROLL
            for (uint32_t i = 0; i < CEIL_DIV(kNumInt4s, kNumLoadThreads); ++i) {
                uint32_t index = i * kNumLoadThreads + ctx.load_thread_id();
                uint32_t row = index / kSmemStride;
                uint32_t col = index % kSmemStride;
                bool valid_n = kWeightShapeN >= kCoveredShapeN || is_full_n_tile || col_offset * kPackSizeK / 4 + col < kGmemStride;
                bool valid_k = kWeightShapeK >= kCoveredShapeK || is_full_k_tile || row_offset + row < kWeightShapeK / kPackSizeK;
                bool valid = valid_n && valid_k;
                legacy_load_zfill_pred<kUseCpAsync>(gmem_ptr + row * kGmemStride + col,
                                                    smem_addr + index * sizeof(int4),
                                                    valid,
                                                    kNumInt4s % kNumLoadThreads == 0 || index < kNumInt4s);
            }
        } else {
            legacy_load_2d<kUseCpAsync, kNumInt4s, kNumLoadThreads, kGmemStride, kSmemStride, kLoadThreadOffset, int4, kEvictWeightsFirst>(gmem_ptr,
                                                                                                                                           smem_addr);
        }
    }

    CUDA_INLINE
    void advance() {
        if constexpr (kUsePackedBounds) remaining_k_rows -= int32_t(BlockShape::K / kPackSizeK);
        if constexpr (kUsePrecomputedFlatBounds) remaining_k_chunks -= int32_t(BlockShape::K * ElementQB::kBits / 128);
        if constexpr (Ctx::kUseRawWeight || Ctx::kUseFlatWeight) {
            row_offset += BlockShape::K;
            if constexpr (!kUseTma) gmem_ptr += BlockShape::K * ElementQB::kBits / 128 * (Ctx::kUseFlatWeight ? kWeightShapeN : 1);
            return;
        }
        row_offset += BlockShape::K / kPackSizeK;
        if constexpr (!kUseAiu) gmem_ptr += kGmemStride * BlockShape::K / kPackSizeK;
    }

    CUDA_INLINE
    void seek(uint32_t expert_id, uint32_t n_block_id, uint32_t k_block_id) {
        expert_index = expert_id;
        if constexpr (Ctx::kUseRawWeight || Ctx::kUseFlatWeight) {
            row_offset = k_block_id * BlockShape::K;
            col_offset = n_block_id * BlockShape::N;
            if constexpr (kUsePrecomputedFlatBounds) {
                remaining_n_chunks = int32_t(kWeightShapeN / kFlatChunkRows) - int32_t(col_offset / kFlatChunkRows);
                uint32_t thread_column = ctx.load_thread_id() / kFlatChunkRows;
                remaining_k_chunks = int32_t(kWeightShapeK * ElementQB::kBits / 128) - int32_t(row_offset * ElementQB::kBits / 128 + thread_column);
            }
            if constexpr (!kUseTma) {
                if constexpr (Ctx::kUseFlatWeight) {
                    uint64_t expert_offset = uint64_t(expert_id) * kWeightShapeN * kWeightShapeK;
                    uint64_t offset = expert_offset + uint64_t(row_offset) * kWeightShapeN;
                    gmem_ptr = gmem_ptr_raw + offset * ElementQB::kBits / 128 + n_block_id * BlockShape::N;
                } else {
                    uint64_t offset = (uint64_t(expert_id) * kWeightShapeN + col_offset) * kWeightShapeK + row_offset;
                    gmem_ptr = gmem_ptr_raw + offset * ElementQB::kBits / 128;
                }
            }
            return;
        }
        row_offset = k_block_id * (BlockShape::K / kPackSizeK);
        col_offset = n_block_id * BlockShape::N;
        if constexpr (kUsePackedBounds) {
            uint32_t thread_id = ctx.load_thread_id();
            is_valid_n = kWeightShapeN >= kCoveredShapeN || n_block_id * kSmemStride + thread_id % kSmemStride < kGmemStride;
            remaining_k_rows = int32_t(kWeightShapeK / kPackSizeK) - int32_t(row_offset + thread_id / kSmemStride);
        }

        uint64_t gmem_offset = expert_id * kGmemExpertStride;
        if constexpr (!kUseAiu) gmem_offset += n_block_id * kSmemStride + k_block_id * (kGmemStride * BlockShape::K / kPackSizeK);
        gmem_ptr = gmem_ptr_raw + gmem_offset;
    }
};

#include <humming/kernel/common.cuh>
struct _HummingPchStop {};

#define HUMMING_SM_VERSION 90
#define HUMMING_SHAPE_N 8192
#define HUMMING_SHAPE_K 8192
#define HUMMING_PAD_SHAPE_N 0
#define HUMMING_PAD_SHAPE_K 0
#define HUMMING_NUM_EXPERTS 0
#define HUMMING_INPUT_SCALE_GROUP_SIZE 0
#define HUMMING_WEIGHT_SCALE_GROUP_SIZE 32
#define HUMMING_WEIGHT_SCALE_GROUP_SIZE_N 0
#define HUMMING_USE_INT_WEIGHT_SCALE 0
#define HUMMING_USE_FUSED_E8M0_SCALE 1
#define HUMMING_HAS_ZERO_POINT 0
#define HUMMING_IS_FP_ZERO_POINT 0
#define HUMMING_HAS_BIAS 0
#define HUMMING_USE_PACKED_K_LAYOUT 0
#define HUMMING_IS_CHANNEL_WEIGHT_SCALE 0
#define HUMMING_IS_BLOCK_WEIGHT_SCALE 0
#define HUMMING_IS_GROUP_WEIGHT_SCALE 1
#define HUMMING_IS_TENSOR_WEIGHT_SCALE 0
#define HUMMING_IS_CHANNEL_WEIGHT_SCALE_2 0
#define HUMMING_IS_TENSOR_WEIGHT_SCALE_2 1
#define HUMMING_HAS_CHANNEL_WEIGHT_SCALE 0
#define HUMMING_HAS_TENSOR_WEIGHT_SCALE 1
#define HUMMING_HAS_INPUT_SCALE 1
#define HUMMING_HAS_INPUT_SCALE_2 0
#define HUMMING_IS_GROUP_INPUT_SCALE 0
#define HUMMING_IS_TOKEN_INPUT_SCALE 1
#define HUMMING_IS_TENSOR_INPUT_SCALE 0
#define HUMMING_IS_TOKEN_INPUT_SCALE_2 0
#define HUMMING_IS_TENSOR_INPUT_SCALE_2 0
#define HUMMING_USE_RAW_WEIGHT 0
#define HUMMING_USE_FLAT_WEIGHT 0
#define HUMMING_USE_LDMATRIX_DEQUANT 0
#define HUMMING_USE_NATIVE_DEQUANT 0
#define HUMMING_USE_BLOCK_SCALED_MMA 0
#define HUMMING_MMA_SCALE_GROUP_SIZE 32
#define HUMMING_WEIGHT_SHAPE_N 8192
#define HUMMING_WEIGHT_SHAPE_K 8192

#define HUMMING_USE_F16_ACCUM 0
#define HUMMING_USE_BATCH_INVARIANT 0
#define HUMMING_USE_M_MAJOR_INPUT_SCALE 0
#define HUMMING_GEMM_TYPE_ID 0
#define HUMMING_IS_INDEXED_GEMM 0
#define HUMMING_IS_GROUPED_GEMM 0
#define HUMMING_IS_GROUPED_CONTIGUOUS_GEMM 0
#define HUMMING_IS_GROUPED_MASKED_GEMM 0

#define HUMMING_USE_STREAM_K 0
#define HUMMING_WGMMA_USE_LATE_AS 0
#define HUMMING_WGMMA_SPLIT_ISSUE_WAIT 1
#define HUMMING_NUM_STAGES 4
#define HUMMING_PRODUCER_STAGE_UNROLL 1
#define HUMMING_CONSUMER_STAGE_UNROLL 4
#define HUMMING_PRODUCER_REGISTERS 40
#define HUMMING_NUM_CTAS_PER_SM 1
#define HUMMING_UMMA_NUM_DEQUANT_WARPGROUPS 1
#define HUMMING_UMMA_CTA_GROUP_SIZE 1
#define HUMMING_UMMA_SPLIT_ASYNC_LOADS 0
#define HUMMING_OUTPUT_CHUNK_ROWS 0
#define HUMMING_USE_WARP_SPEC 1
#define HUMMING_USE_TMA 1
#define HUMMING_USE_TMA_A 1
#define HUMMING_USE_TMA_AS 0
#define HUMMING_USE_TMA_AS2 0
#define HUMMING_USE_TMA_B 1
#define HUMMING_USE_TMA_C 1
#define HUMMING_USE_TMA_BS 1
#define HUMMING_USE_TMA_BS2 0
#define HUMMING_USE_TMA_BZP 0
#define HUMMING_USE_TMA_BIAS 0
#define HUMMING_MULTI_CAST_SIZE_A 1
#define HUMMING_MULTI_CAST_SIZE_B 1
#define HUMMING_USE_PDL 0
#define HUMMING_RASTER_GROUP_M 1
#define HUMMING_EVICT_WEIGHTS_FIRST 0
#define HUMMING_MMA_TYPE_ID 1
#define HUMMING_USE_UMMA_SS 0
#define HUMMING_NUM_THREADS 384
#define HUMMING_NUM_MATH_THREADS 256
#define HUMMING_NUM_LOAD_THREADS 128
#define HUMMING_CONSUMER_REGISTERS 232
#define HUMMING_SMEM_REUSE_MODE_ID 0

#define HUMMING_USE_UMMA_PIPELINE 0
#define HUMMING_BLOCK_SHAPE_M 88
#define HUMMING_BLOCK_SHAPE_N 256
#define HUMMING_BLOCK_SHAPE_K 128

#include <humming/utils/storage.cuh>

#include <humming/kernel/humming_ws.cuh>

class MmaOpClass {
   public:
    using ElementB = FloatingPointType<8, 4, 3>;
    static constexpr MmaType kMmaType = MmaType::WGMMA;
    using MmaShape = Shape<88, 64, 32>;

    using ValTypeC = float;
    using ValTypeD = float;

    static constexpr uint32_t kATypeBits = 8;
    static constexpr uint32_t kBTypeBits = 8;
    static constexpr uint32_t kCTypeBits = 32;
    static constexpr uint32_t kDTypeBits = 32;
    static constexpr bool kNativeMixed = false;

    using BRegisters = uint32_t[4];
    using CRegisters = float[44];
    using DRegisters = float[44];

    CUDA_INLINE
    static void fma(uint64_t &desc, uint32_t *b, float *d, bool pred = true) {
        asm volatile(
            "{\n"
            ".reg .pred p;\n"
            "setp.ne.b32 p, %49, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n88k32.f32.e4m3.e4m3 "
            "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, "
            "%29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43}, {%44, %45, %46, %47}, %48, p, 1, 1;\n"
            "}\n"
            : "+f"(d[0]),
              "+f"(d[1]),
              "+f"(d[2]),
              "+f"(d[3]),
              "+f"(d[4]),
              "+f"(d[5]),
              "+f"(d[6]),
              "+f"(d[7]),
              "+f"(d[8]),
              "+f"(d[9]),
              "+f"(d[10]),
              "+f"(d[11]),
              "+f"(d[12]),
              "+f"(d[13]),
              "+f"(d[14]),
              "+f"(d[15]),
              "+f"(d[16]),
              "+f"(d[17]),
              "+f"(d[18]),
              "+f"(d[19]),
              "+f"(d[20]),
              "+f"(d[21]),
              "+f"(d[22]),
              "+f"(d[23]),
              "+f"(d[24]),
              "+f"(d[25]),
              "+f"(d[26]),
              "+f"(d[27]),
              "+f"(d[28]),
              "+f"(d[29]),
              "+f"(d[30]),
              "+f"(d[31]),
              "+f"(d[32]),
              "+f"(d[33]),
              "+f"(d[34]),
              "+f"(d[35]),
              "+f"(d[36]),
              "+f"(d[37]),
              "+f"(d[38]),
              "+f"(d[39]),
              "+f"(d[40]),
              "+f"(d[41]),
              "+f"(d[42]),
              "+f"(d[43])
            : "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "l"(desc), "r"((uint32_t)pred));
    };
    CUDA_INLINE
    static void fma(uint64_t &desc, uint64_t &b_desc, float *d, bool pred = true) {
        asm volatile(
            "{\n"
            ".reg .pred p;\n"
            "setp.ne.b32 p, %46, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n88k32.f32.e4m3.e4m3 "
            "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, "
            "%29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43}, %44, %45, p, 1, 1;\n"
            "}\n"
            : "+f"(d[0]),
              "+f"(d[1]),
              "+f"(d[2]),
              "+f"(d[3]),
              "+f"(d[4]),
              "+f"(d[5]),
              "+f"(d[6]),
              "+f"(d[7]),
              "+f"(d[8]),
              "+f"(d[9]),
              "+f"(d[10]),
              "+f"(d[11]),
              "+f"(d[12]),
              "+f"(d[13]),
              "+f"(d[14]),
              "+f"(d[15]),
              "+f"(d[16]),
              "+f"(d[17]),
              "+f"(d[18]),
              "+f"(d[19]),
              "+f"(d[20]),
              "+f"(d[21]),
              "+f"(d[22]),
              "+f"(d[23]),
              "+f"(d[24]),
              "+f"(d[25]),
              "+f"(d[26]),
              "+f"(d[27]),
              "+f"(d[28]),
              "+f"(d[29]),
              "+f"(d[30]),
              "+f"(d[31]),
              "+f"(d[32]),
              "+f"(d[33]),
              "+f"(d[34]),
              "+f"(d[35]),
              "+f"(d[36]),
              "+f"(d[37]),
              "+f"(d[38]),
              "+f"(d[39]),
              "+f"(d[40]),
              "+f"(d[41]),
              "+f"(d[42]),
              "+f"(d[43])
            : "l"(b_desc), "l"(desc), "r"((uint32_t)pred));
    };
};

class LayerConfig {
   public:
    static constexpr auto kSmVersion = 90u;
    static constexpr auto kShapeN = 8192u;
    static constexpr auto kShapeK = 8192u;
    static constexpr auto kPadShapeN = 0u;
    static constexpr auto kPadShapeK = 0u;
    static constexpr auto kNumExperts = 0u;
    static constexpr auto kInputQuantMode = InputQuantizationMode::DynamicToken;
    static constexpr auto kInputScaleGroupSize = 0u;
    static constexpr auto kWeightScaleGroupSize = 32u;
    static constexpr auto kWeightScaleGroupSizeN = 0u;
    static constexpr auto kWeightScaleType = WeightScaleType::GROUP;
    static constexpr auto kWeightScale2Type = WeightScale2Type::TENSOR;
    static constexpr auto kUseIntWeightScale = false;
    static constexpr auto kUseFusedE8m0Scale = true;
    static constexpr auto kHasZeroPoint = false;
    static constexpr auto kIsFpZeroPoint = false;
    static constexpr auto kHasBias = false;
    static constexpr auto kUsePackedKLayout = false;
    static constexpr auto kIsChannelWeightScale = false;
    static constexpr auto kIsBlockWeightScale = false;
    static constexpr auto kIsGroupWeightScale = true;
    static constexpr auto kIsTensorWeightScale = false;
    static constexpr auto kIsChannelWeightScale2 = false;
    static constexpr auto kIsTensorWeightScale2 = true;
    static constexpr auto kHasChannelWeightScale = false;
    static constexpr auto kHasTensorWeightScale = true;
    static constexpr auto kHasInputScale = true;
    static constexpr auto kHasInputScale2 = false;
    static constexpr auto kIsGroupInputScale = false;
    static constexpr auto kIsTokenInputScale = true;
    static constexpr auto kIsTensorInputScale = false;
    static constexpr auto kIsTokenInputScale2 = false;
    static constexpr auto kIsTensorInputScale2 = false;
    static constexpr auto kUseRawWeight = false;
    static constexpr auto kUseFlatWeight = false;
    static constexpr auto kUseLdmatrixDequant = false;
    static constexpr auto kUseNativeDequant = false;
    static constexpr auto kUseBlockScaledMma = false;
    static constexpr auto kMmaScaleGroupSize = 32u;
    static constexpr auto kWeightShapeN = 8192u;
    static constexpr auto kWeightShapeK = 8192u;
};

class ComputeConfig {
   public:
    static constexpr auto kUseF16Accum = false;
    static constexpr auto kUseBatchInvariant = false;
    static constexpr auto kUseMMajorInputScale = false;
    static constexpr auto kGemmType = GemmType::DENSE;
    static constexpr auto kGemmTypeId = 0u;
    static constexpr auto kIsIndexedGemm = false;
    static constexpr auto kIsGroupedGemm = false;
    static constexpr auto kIsGroupedContiguousGemm = false;
    static constexpr auto kIsGroupedMaskedGemm = false;
};

class TuningConfig {
   public:
    static constexpr auto kMmaType = MmaType::WGMMA;
    static constexpr auto kUseStreamK = false;
    static constexpr auto kWgmmaUseLateAS = false;
    static constexpr auto kWgmmaSplitIssueWait = true;
    static constexpr auto kNumStages = 4u;
    static constexpr auto kProducerStageUnroll = 1u;
    static constexpr auto kConsumerStageUnroll = 4u;
    static constexpr auto kProducerRegisters = 40u;
    static constexpr auto kNumCtasPerSm = 1u;
    static constexpr auto kUmmaNumDequantWarpgroups = 1u;
    static constexpr auto kUmmaCtaGroupSize = 1u;
    static constexpr auto kUmmaSplitAsyncLoads = false;
    static constexpr auto kOutputChunkRows = 0u;
    static constexpr auto kUseWarpSpec = true;
    static constexpr auto kUseTma = true;
    static constexpr auto kUseTmaA = true;
    static constexpr auto kUseTmaAS = false;
    static constexpr auto kUseTmaAS2 = false;
    static constexpr auto kUseTmaB = true;
    static constexpr auto kUseTmaC = true;
    static constexpr auto kUseTmaBS = true;
    static constexpr auto kUseTmaBS2 = false;
    static constexpr auto kUseTmaBZP = false;
    static constexpr auto kUseTmaBias = false;
    static constexpr auto kSmemReuseMode = SmemReuseMode::NONE;
    static constexpr auto kMultiCastSizeA = 1u;
    static constexpr auto kMultiCastSizeB = 1u;
    static constexpr auto kUsePdl = false;
    static constexpr auto kRasterGroupM = 1u;
    static constexpr auto kEvictWeightsFirst = false;
    static constexpr auto kMmaTypeId = 1u;
    static constexpr auto kUseUmmaSs = false;
    static constexpr auto kNumThreads = 384u;
    static constexpr auto kNumMathThreads = 256u;
    static constexpr auto kNumLoadThreads = 128u;
    static constexpr auto kConsumerRegisters = 232u;
    static constexpr auto kSmemReuseModeId = 0u;
    static constexpr bool kUseNativeLdmatrixDequant = false;
};

using SharedStorageType = SharedStorage<MmaOpClass,
                                        Shape<88, 256, 128>,
                                        Shape<88, 32, 128>,
                                        FloatingPointType<8, 4, 3>,
                                        FloatingPointType<4, 2, 1>,
                                        FloatingPointType<8, 8, 0>,
                                        LayerConfig,
                                        ComputeConfig,
                                        TuningConfig>;

#include <humming/kernel/process.cuh>
constexpr auto target = humming<MmaOpClass,
                                Shape<0, 8192, 8192>,
                                Shape<88, 256, 128>,
                                Shape<88, 32, 128>,
                                Shape<0, 0, 0>,
                                FloatingPointType<8, 4, 3>,
                                FloatingPointType<4, 2, 1>,
                                FloatingPointType<16, 5, 10>,
                                FloatingPointType<8, 8, 0>,
                                LayerConfig,
                                ComputeConfig,
                                TuningConfig>;
constexpr int M = 4096, N = 8192, K = 8192, Grid = 78;
constexpr int Smem = sizeof(SharedStorageType);
static_assert(Smem <= 227 * 1024);
#define CHECK(expr)                                                               \
    do {                                                                          \
        auto err = (expr);                                                        \
        if (int(err) != 0) {                                                      \
            fprintf(stderr, "%s failed (%d) at %d\n", #expr, int(err), __LINE__); \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

template <class T>
T *allocate(size_t count) {
    T *p;
    CHECK(cudaMalloc(&p, count * sizeof(T)));
    return p;
}
__device__ unsigned hash32(unsigned x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}
__global__ void init_a(__nv_fp8_e4m3 *a, float *af, float *as, bool mixed) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned v = hash32(i ^ 1729u);
    float x = mixed ? float(v >> 8) * 0x1p-23f - 1.f : ((v & 1) ? 1.f : -1.f);
    a[i] = __nv_fp8_e4m3(x);
    af[i] = float(a[i]);
    if (i < M) as[i] = 1.f;
}
// Generate logical B[N,K] independently of the Humming register layout.
// E8M0 b spans [116,127] (unit: 127). e = b - min(b) + 1.
__global__ void init_b(unsigned *raw, unsigned char *scales, float *bs2, float *bf, bool mixed) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned n = i / (K / 8), group = (i % (K / 8)) / 4;
    unsigned e = mixed ? 1 + hash32((i / 4) ^ 1729u) % 12 : 1;
    if (i % 4 == 0) scales[group * N + (n / 64) * 64 + (n % 8) * 8 + (n % 64) / 8] = e;
    if (i == 0) *bs2 = mixed ? 0x1p-12f : 0.5f;
    unsigned packed = 0;
    constexpr float mag[] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        unsigned x = hash32((i * 8 + j) ^ 0x9e3779b9u);
        unsigned q = mixed ? x & 15u : (x & 8u) | 2u;
        bf[i * 8 + j] = ((q & 8) ? -1.f : 1.f) * mag[q & 7] * ldexpf(1.f, mixed ? int(e) - 12 : 0);
        packed |= (q == 8 ? 0 : q) << (j * 4);
    }
    raw[i] = packed;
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
int main(int argc, char **argv) {
    if (argc < 2 || argc > 3 || (strcmp(argv[1], "unit") && strcmp(argv[1], "mixed"))) {
        fprintf(stderr, "usage: bench unit|mixed [--profile|--save=FILE|--compare=FILE]\n");
        return 2;
    }
    const bool mixed = !strcmp(argv[1], "mixed");
    const char *option = argc == 3 ? argv[2] : "";
    const bool profile = !strcmp(option, "--profile");
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("%s M=%d N=%d K=%d grid=%d threads=384 smem=%d case=%s\n", prop.name, M, N, K, Grid, Smem, argv[1]);
    auto a = allocate<__nv_fp8_e4m3>(M * K);
    auto raw = allocate<unsigned>(N * K / 8), b = allocate<unsigned>(N * K / 8);
    auto c = allocate<half>(M * N);
    auto bs = allocate<unsigned char>(N * K / 32);
    auto as = allocate<float>(M), bs2 = allocate<float>(1);
    auto af = allocate<float>(M * K), bf = allocate<float>(N * K), ref = allocate<float>(M * N);
    init_a<<<M * K / 256, 256>>>(a, af, as, mixed);
    init_b<<<N * K / (8 * 256), 256>>>(raw, bs, bs2, bf, mixed);

    CHECK(cudaGetLastError());
    cublasHandle_t h;
    CHECK(cublasCreate(&h));
    float alpha = 1.f, beta = 0.f;
    CHECK(cublasGemmEx(h,
                       CUBLAS_OP_T,
                       CUBLAS_OP_N,
                       N,
                       M,
                       K,
                       &alpha,
                       bf,
                       CUDA_R_32F,
                       K,
                       af,
                       CUDA_R_32F,
                       K,
                       &beta,
                       ref,
                       CUDA_R_32F,
                       N,
                       CUBLAS_COMPUTE_32F_PEDANTIC,
                       CUBLAS_GEMM_DEFAULT));
    CHECK(cublasDestroy(h));
    auto mapA = descriptor(a, CU_TENSOR_MAP_DATA_TYPE_UINT8, {K, M}, {K}, {128, 88}, CU_TENSOR_MAP_SWIZZLE_128B);
    auto mapB = descriptor(raw, CU_TENSOR_MAP_DATA_TYPE_INT32, {4, N, K / 32}, {K / 2, 16}, {4, 256, 4});
    auto mapS = descriptor(bs, CU_TENSOR_MAP_DATA_TYPE_UINT8, {16, N / 16, K / 32, 1}, {16, N, N * K / 32}, {16, 16, 4, 1});
    auto mapC = descriptor(c,
                           CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
                           {64, M, N / 64},
                           {2 * N, 128},
                           {64, SharedStorageType::kOutputTileRows, SharedStorageType::kOutputTileColumns / 64},
                           CU_TENSOR_MAP_SWIZZLE_128B);
    void *nil = nullptr;
    unsigned rows = M, top = 1;
    bool expert = false;
    void *args[] = {&mapA, &mapB, &mapC, &as, &nil, &mapS, &nil, &nil, &bs2, &nil, &nil, &nil, &nil, &nil, &nil, &rows, &top, &expert};
    CHECK(cudaFuncSetAttribute(target, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem));
    auto launch = [&]() { CHECK(cudaLaunchKernel((const void *)target, dim3(Grid), dim3(TuningConfig::kNumThreads), args, Smem, nullptr)); };
    std::vector<float> reference(M * N);
    std::vector<half> output(M * N), gold;
    CHECK(cudaMemcpy(reference.data(), ref, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    if (!strncmp(option, "--compare=", 10)) {
        gold.resize(M * N);
        auto file = fopen(option + 10, "rb");
        if (!file || fread(gold.data(), sizeof(half), M * N, file) != M * N || fgetc(file) != EOF) return 3;
        fclose(file);
    } else if (*option && !profile && strncmp(option, "--save=", 7))
        return 2;
    auto verify = [&]() {
        CHECK(cudaMemcpy(output.data(), c, M * N * sizeof(half), cudaMemcpyDeviceToHost));
        double peak = 0, norm = 0, error = 0;
        for (int i = 0; i < M * N; ++i) {
            double d = double(__half2float(output[i])) - reference[i];
            if (!std::isfinite(d)) {
                fprintf(stderr, "nonfinite %d\n", i);
                exit(4);
            }
            peak = std::max(peak, std::abs(d));
            error += d * d;
            norm += double(reference[i]) * reference[i];
        }
        double rel = sqrt(error / norm);
        bool exact = gold.empty() || !memcmp(output.data(), gold.data(), M * N * sizeof(half));
        printf("count=%d max_abs=%.9g rel_l2=%.9g upstream=%s\n", M * N, peak, rel, gold.empty() ? "reference" : exact ? "exact" : "mismatch");
        if (!exact || !(rel <= (mixed ? 0.003 : 0.) && peak <= (mixed ? 2. : 0.))) exit(5);
    };
    CHECK(cudaMemset(c, 255, M * N * sizeof(half)));
    launch();
    verify();
    if (!strncmp(option, "--save=", 7)) {
        auto file = fopen(option + 7, "wb");
        if (!file || fwrite(output.data(), sizeof(half), M * N, file) != M * N || fclose(file)) return 3;
    }
    for (int i = 1; i < 5; ++i) launch();
    if (profile) {
        launch();
        CHECK(cudaDeviceSynchronize());
        return 0;
    }
    cudaEvent_t event[8];
    for (auto &e : event) CHECK(cudaEventCreate(&e));
    for (int i = 0; i < 7; ++i) {
        CHECK(cudaEventRecord(event[i]));
        for (int j = 0; j < 3; ++j) launch();
    }
    CHECK(cudaEventRecord(event[7]));
    CHECK(cudaEventSynchronize(event[7]));
    printf("warmup=5 runs=7 batch=3 samples_us:");
    for (int i = 0; i < 7; ++i) {
        float ms;
        CHECK(cudaEventElapsedTime(&ms, event[i], event[i + 1]));
        printf(" %.6f", double(ms) * 1000 / 3);
    }
    printf("\n");
    verify();
    for (auto e : event) CHECK(cudaEventDestroy(e));
    for (auto ptr : std::vector<void *>{a, b, c, raw, bs, as, bs2, af, bf, ref}) CHECK(cudaFree(ptr));
}
