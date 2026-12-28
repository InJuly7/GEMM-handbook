// SPDX-License-Identifier: Apache-2.0
// a25_axor | s20_lop | A 采用 64 B 布局与匹配的 WGMMA 描述符
// Humming 2c3631b, SM90a, CUDA 12.8.
// export H=third-party/humming/humming/include
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a --expt-relaxed-constexpr -I$H -o b W4A8/ablations/a25_axor.cu -lcublas -lcuda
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
#define G2SMemoryLoaderA DefaultG2SMemoryLoaderA
#include <humming/memory/g2s_loader/loader_a.cuh>
#undef G2SMemoryLoaderA
// Inlined from humming/memory/g2s_loader/loader_a.cuh
template <class Ctx>
class G2SMemoryLoaderA {
   private:
    using SharedStorage = typename Ctx::SharedStorage;
    using ProblemShape = typename Ctx::ProblemShape;
    using BlockShape = typename Ctx::BlockShape;
    using PadShape = typename Ctx::PadShape;
    using ElementA = typename Ctx::ElementA;

    static constexpr bool kUseWarpSpec = Ctx::kUseWarpSpec;
    static constexpr bool kUseTma = Ctx::kUseTmaA;
    static constexpr bool kUseCpAsync = Ctx::kUseCpAsync;
    static constexpr bool kIsIndexedGemm = Ctx::kIsIndexedGemm;

    static constexpr bool kSplitAsyncLoads = Ctx::kUseUmmaSplitLoads && Ctx::kUseUmmaAsyncActivationLoads;
    static constexpr uint32_t kNumLoadThreads = kSplitAsyncLoads ? Ctx::kNumLoadThreads - 32 : Ctx::kNumLoadThreads;
    static constexpr uint32_t kMultiCastSizeA = Ctx::kMultiCastSizeA;

    static constexpr uint32_t kSmemStride = BlockShape::K * ElementA::kBits / 32 / 4;
    static constexpr uint32_t kGmemStride = (ProblemShape::K - PadShape::K) * ElementA::kBits / 32 / 4;
    static constexpr uint32_t kLoadRows = BlockShape::M / Ctx::kUmmaCtaGroupSize;
    static constexpr uint32_t kNumInt4s = kSmemStride * kLoadRows;
    static constexpr uint32_t kColOffsetToElem = MAX(ElementA::kBits, 8) / ElementA::kBits;

    static_assert(BlockShape::K * ElementA::kBits >= 512);
    static constexpr uint32_t kSwizzleBytes = 64;
    static constexpr uint32_t kNumTmaLoadsPerLine = CEIL_DIV(BlockShape::K * ElementA::kBits, kSwizzleBytes * 8);
    static constexpr uint32_t kLoadIters = CEIL_DIV(kNumInt4s, kNumLoadThreads);

    CUDA_INLINE uint32_t get_async_load_thread_id() const { return ctx.load_thread_id() - (kSplitAsyncLoads ? 32 : 0); }

    CUDA_INLINE uint32_t get_tail_smem_addr(uint32_t smem_addr, uint32_t offset) {
        uint32_t byte_offset = offset * sizeof(int4);
        if constexpr (Ctx::kUseMxmma && kUseCpAsync) {
            // CUDA 13.3 ptxas can reuse the shared-base register for shape_m when
            // rematerializing a tail-copy address across interleaved MXMMA/TMA work.
            // Keep the base-plus-offset dependency explicit in the inline PTX.
            uint32_t destination;
            asm volatile("add.u32 %0, %1, %2;" : "=r"(destination) : "r"(smem_addr), "r"(byte_offset));
            return destination;
        }
        return smem_addr + byte_offset;
    }

   public:
    Ctx &ctx;
    const CUtensorMap *tensor_map_ptr;
    const int4 *gmem_ptr_raw;
    const int4 *gmem_ptr;

    uint32_t shape_m;
    uint32_t block_shape_m;
    uint32_t load_row_index[kLoadIters];
    uint32_t row_offset;
    uint32_t col_offset;
    // cp.async copies whole 16-byte vectors; keep the tail bound in those units.
    int32_t remaining_k_vectors;

    CUDA_INLINE
    G2SMemoryLoaderA(Ctx &ctx) : ctx(ctx), shape_m(ctx.params.shape_m) {
        const void *ptr = ctx.params.a;
        if constexpr (kUseTma) {
            tensor_map_ptr = reinterpret_cast<const CUtensorMap *>(ptr);
        } else {
            gmem_ptr_raw = reinterpret_cast<const int4 *>(ptr);
        }
    }

    template <bool kShouldAdvance = true>
    CUDA_INLINE void load(uint32_t stage_id, void *mbar_ptr) {
        const uint32_t smem_addr = ctx.smem_stage_a_addr(stage_id);
        if constexpr (USE_PPU && !kIsIndexedGemm && kUseCpAsync && !kUseTma)
            load_aiu(smem_addr);
        else if constexpr (kUseTma)
            load_tma(smem_addr, mbar_ptr);
        else
            load_legacy(smem_addr, stage_id);
        if constexpr (kShouldAdvance) advance();
    }

    CUDA_INLINE
    void load_aiu(uint32_t smem_addr) {
        const uint32_t warp_id = ctx.load_thread_id() / 32;
        PRAGMA_UNROLL
        for (uint32_t slab = warp_id; slab < CEIL_DIV(BlockShape::K, 1024 / ElementA::kBits); slab += kNumLoadThreads / 32) {
            aiu_load_gmem<ElementA::kBits>(gmem_ptr_raw,
                                           smem_addr + BlockShape::M * 1024 / 128 * slab * sizeof(int4),
                                           shape_m,
                                           ProblemShape::K - PadShape::K,
                                           row_offset,
                                           col_offset + slab * 1024 / ElementA::kBits,
                                           BlockShape::M,
                                           MIN(1024 / ElementA::kBits, BlockShape::K));
        }
    }

    CUDA_INLINE
    void load_tma(uint32_t smem_addr, void *mbar_ptr) {
        uint32_t thread_id = ctx.load_thread_id();
        if constexpr (Ctx::kUseUmmaSplitLoads) thread_id -= 32;
        if constexpr (Ctx::kUseWgmmaTmaAPack) {
            if (thread_id == 0 && (kMultiCastSizeA == 1 || blockIdx.x % kMultiCastSizeA == 0))
                tma_load_3d<kMultiCastSizeA>(tensor_map_ptr, smem_addr, mbar_ptr, 0, row_offset, col_offset / (1024 / ElementA::kBits));
        } else if (thread_id < kNumTmaLoadsPerLine) {
            const uint32_t block_idx = thread_id;
            const uint32_t smem_byte_offset = BlockShape::M / Ctx::kUmmaCtaGroupSize * 4 * block_idx * sizeof(int4);
            const uint32_t col_offset2 = col_offset + 64 * block_idx;
            if constexpr (kMultiCastSizeA == 1) {
                tma_load_2d<1, false, Ctx::kUseUmmaCooperativeTma ? 2 : 1>(tensor_map_ptr,
                                                                           smem_addr + smem_byte_offset,
                                                                           mbar_ptr,
                                                                           col_offset2,
                                                                           row_offset);
            } else if (blockIdx.x % kMultiCastSizeA == 0) {
                tma_load_2d<kMultiCastSizeA>(tensor_map_ptr, smem_addr + smem_byte_offset, mbar_ptr, col_offset2, row_offset);
            }
        }
    }

    CUDA_INLINE
    void prefetch_tma() {
        if constexpr (kUseTma) {
            uint32_t thread_id = ctx.load_thread_id();
            if constexpr (Ctx::kUseUmmaSplitLoads) thread_id -= 32;
            if constexpr (Ctx::kUseWgmmaTmaAPack) {
                if (thread_id == 0 && (kMultiCastSizeA == 1 || blockIdx.x % kMultiCastSizeA == 0))
                    tma_prefetch_3d(tensor_map_ptr, 0, row_offset, col_offset / (1024 / ElementA::kBits));
            } else if (thread_id < kNumTmaLoadsPerLine && (kMultiCastSizeA == 1 || blockIdx.x % kMultiCastSizeA == 0)) {
                const uint32_t block_idx = thread_id;
                const uint32_t col_offset2 = col_offset + 64 * block_idx;
                tma_prefetch_2d(tensor_map_ptr, col_offset2, row_offset);
            }
        }
    }

    CUDA_INLINE
    void load_legacy(uint32_t smem_addr, uint32_t stage_id) {
        if constexpr (kSwizzleBytes == 128) {
            load_legacy_swizzled_128B(smem_addr, stage_id);
        } else if constexpr (kSwizzleBytes == 64) {
            load_legacy_swizzled_64B(smem_addr, stage_id);
        }
    }

    CUDA_INLINE
    void load_legacy_swizzled_128B(uint32_t smem_addr, uint32_t stage_id) {
        static_assert(BlockShape::K * ElementA::kBits >= 1024);
        uint32_t thread_id = get_async_load_thread_id();
        uint32_t smem_uint = offsetof(SharedStorage, stages) + stage_id * Ctx::kStageStride;
        uint32_t smem_base = smem_uint / 128 % 8;

        PRAGMA_UNROLL
        for (uint32_t i = 0; i < kLoadIters; i++) {
            uint32_t smem_offset = i * kNumLoadThreads + thread_id;
            uint32_t smem_row = smem_offset / 8;
            uint32_t smem_col = smem_offset % 8;
            uint32_t smem_swizzled_col = smem_col ^ ((smem_row + smem_base) % 8);
            uint32_t smem_swizzled_offset = smem_row * 8 + smem_swizzled_col;

            uint32_t gmem_col = smem_row / kLoadRows * 8 + smem_col;
            uint32_t gmem_row = kIsIndexedGemm ? load_row_index[i] : (smem_row % kLoadRows);
            uint32_t gmem_offset = gmem_row * kGmemStride + gmem_col;

            bool pred0;
            if constexpr (kUseCpAsync)
                pred0 = int32_t(gmem_col) < remaining_k_vectors;
            else
                pred0 = (gmem_col * (128 / ElementA::kBits) + col_offset * kColOffsetToElem) < (ProblemShape::K - PadShape::K);
            bool pred1 = kNumInt4s % kNumLoadThreads == 0 || i != kLoadIters - 1 || smem_offset < kNumInt4s;
            bool pred2 = gmem_row < (kIsIndexedGemm ? shape_m : block_shape_m);

            if constexpr ((ProblemShape::K - PadShape::K) % BlockShape::K == 0) {
                legacy_load_pred<kUseCpAsync>(gmem_ptr + gmem_offset, smem_addr + smem_swizzled_offset * sizeof(int4), pred1 && pred2);
            } else {
                uint32_t destination_addr = get_tail_smem_addr(smem_addr, smem_swizzled_offset);
                legacy_load_zfill_pred<kUseCpAsync>(gmem_ptr + gmem_offset, destination_addr, pred0, pred1 && pred2);
            }
        }
    }

    CUDA_INLINE
    void load_legacy_swizzled_64B(uint32_t smem_addr, uint32_t stage_id) {
        static_assert(BlockShape::K * ElementA::kBits == 512);
        uint32_t thread_id = get_async_load_thread_id();
        uint32_t smem_uint = offsetof(SharedStorage, stages) + stage_id * Ctx::kStageStride;
        uint32_t smem_base = smem_uint / 128 % 4;

        PRAGMA_UNROLL
        for (uint32_t i = 0; i < kLoadIters; i++) {
            uint32_t smem_offset = i * kNumLoadThreads + thread_id;
            uint32_t smem_row = smem_offset / 8;
            uint32_t smem_col = smem_offset % 8;
            uint32_t smem_swizzled_col = smem_col ^ ((smem_row + smem_base) % 4);
            uint32_t smem_swizzled_offset = smem_row * 8 + smem_swizzled_col;

            uint32_t gmem_row = smem_row % (kLoadRows / 2) * 2 + smem_col / 4;
            gmem_row = kIsIndexedGemm ? load_row_index[i] : gmem_row;
            uint32_t gmem_col = smem_col % 4;
            uint32_t gmem_offset = gmem_row * kGmemStride + gmem_col;

            bool pred0;
            if constexpr (kUseCpAsync)
                pred0 = int32_t(gmem_col) < remaining_k_vectors;
            else
                pred0 = (gmem_col * (128 / ElementA::kBits) + col_offset * kColOffsetToElem) < (ProblemShape::K - PadShape::K);
            bool pred1 = kNumInt4s % kNumLoadThreads == 0 || i != kLoadIters - 1 || smem_offset < kNumInt4s;
            bool pred2 = gmem_row < (kIsIndexedGemm ? shape_m : block_shape_m);
            if constexpr ((ProblemShape::K - PadShape::K) % BlockShape::K == 0) {
                legacy_load_pred<kUseCpAsync>(gmem_ptr + gmem_offset, smem_addr + smem_swizzled_offset * sizeof(int4), pred1 && pred2);
            } else {
                uint32_t destination_addr = get_tail_smem_addr(smem_addr, smem_swizzled_offset);
                legacy_load_zfill_pred<kUseCpAsync>(gmem_ptr + gmem_offset, destination_addr, pred0, pred1 && pred2);
            }
        }
    }

    CUDA_INLINE
    void advance() {
        col_offset += BlockShape::K * ElementA::kBits / MAX(ElementA::kBits, 8);
        gmem_ptr += kSmemStride;
        if constexpr (kUseCpAsync && !kUseTma) remaining_k_vectors -= int32_t(kSmemStride);
    }

    CUDA_INLINE
    void seek(uint32_t m_block_id, uint32_t k_block_id, uint32_t current_shape_m, uint32_t m_offset) {
        if constexpr (Ctx::kIsGroupedGemm) {
            shape_m = current_shape_m;
            row_offset = m_offset;
        } else {
            row_offset = m_block_id * BlockShape::M;
        }
        if constexpr (Ctx::kUmmaCtaGroupSize == 2) row_offset += (blockIdx.x % 2) * (BlockShape::M / 2);
        col_offset = k_block_id * (BlockShape::K * ElementA::kBits / MAX(ElementA::kBits, 8));
        if constexpr (kUseCpAsync && !kUseTma) remaining_k_vectors = int32_t(kGmemStride) - int32_t(k_block_id * kSmemStride);
        block_shape_m = row_offset < shape_m ? MIN(shape_m - row_offset, kLoadRows) : 0;

        uint32_t gmem_offset = k_block_id * kSmemStride;
        gmem_offset += kIsIndexedGemm ? 0 : (MIN(row_offset, shape_m) * kGmemStride);
        gmem_ptr = gmem_ptr_raw + gmem_offset;

        if constexpr (kIsIndexedGemm) {
            static_assert(!kUseTma);
            if constexpr (kSplitAsyncLoads)
                if (ctx.load_thread_id() < 32) return;
            uint32_t thread_id = get_async_load_thread_id();

            PRAGMA_UNROLL
            for (uint32_t i = 0; i < kLoadIters; i++) {
                uint32_t smem_offset = i * kNumLoadThreads + thread_id;
                uint32_t smem_row = smem_offset / 8;
                uint32_t smem_col = smem_offset % 8;
                uint32_t gmem_row;

                if constexpr (BlockShape::K * ElementA::kBits >= 1024) {
                    gmem_row = smem_row % kLoadRows;
                } else {
                    gmem_row = smem_row % (kLoadRows / 2) * 2 + smem_col / 4;
                }
                gmem_row += (blockIdx.x % Ctx::kUmmaCtaGroupSize) * kLoadRows;
                load_row_index[i] = ctx.get_rd_row_index()[gmem_row];
            }
        }
    }
};

#include <humming/datatype/dequant.cuh>
#include <humming/datatype/dequant_fused.cuh>
#define WGMMA DefaultWGMMA
#include <humming/mma/wgmma.cuh>
#undef WGMMA
template <class Ctx, class ArithClass>
struct WGMMA {
   public:
    using MmaOpClass = typename Ctx::MmaOpClass;
    using MmaShape = typename Ctx::MmaShape;
    using SharedStorage = typename Ctx::SharedStorage;
    using BlockShape = typename Ctx::BlockShape;
    using WarpShape = typename Ctx::WarpShape;
    using ElementA = typename Ctx::ElementA;
    using ElementQB = typename Ctx::ElementQB;
    using ElementB = typename Ctx::ElementB;
    using ProblemShape = typename Ctx::ProblemShape;
    using PadShape = typename Ctx::PadShape;
    using CRegistersType = typename MmaOpClass::CRegisters;
    using CRegistersArrayType = CRegistersType[WarpShape::N * 4 / MmaShape::N][WarpShape::M / MmaShape::M];

    static constexpr bool kHasZeroPoint = Ctx::kHasZeroPoint;
    static constexpr bool kIsFpZeroPoint = Ctx::kIsFpZeroPoint;
    static constexpr bool kUseFusedE8m0Scale = Ctx::kUseFusedE8m0Scale;

    static constexpr uint32_t kPartMmaShapeK = 256 / ElementA::kBits;
    static constexpr uint32_t kSwizzleBytes = 64;
    static constexpr uint32_t kNumWarpShapeNSplits = !Ctx::kUsePackedKLayout && WarpShape::N == ElementA::kBits * 2 ? 2 : 1;

    static constexpr bool kUsePackedKLayout = Ctx::kUsePackedKLayout;
    static constexpr uint32_t kPackedKFactor = Ctx::kPackedKFactor;
    static constexpr uint32_t kWarpIters = Ctx::kWarpIters;
    static constexpr uint32_t kNumKSlabs = WarpShape::K / kPartMmaShapeK;
    static constexpr uint32_t kRegsBKDim = kUsePackedKLayout ? kNumKSlabs : (kPartMmaShapeK / MmaShape::K);
    static constexpr uint32_t kLastKBlockValidK = (ProblemShape::K - PadShape::K - 1) % BlockShape::K + 1;

    Ctx &ctx;
    ArithClass &arith;
    uint32_t regs_qb[2][kUsePackedKLayout ? kNumKSlabs * ElementQB::kBits / 2 : ElementQB::kBits * (16 / ElementA::kBits)];
    typename MmaOpClass::BRegisters regs_b[2][kUsePackedKLayout ? 1 : (WarpShape::N * 4 / MmaShape::N / kPackedKFactor)][kRegsBKDim];
    alignas(16) CRegistersArrayType regs_c[2];
    uint32_t smem_offset = 0;
    uint32_t m_scale_offset = 0;

    CUDA_INLINE
    WGMMA(Ctx &ctx, ArithClass &arith) : ctx(ctx), arith(arith) {
        constexpr uint32_t kSwizzleSizeK = kSwizzleBytes * 8 / ElementA::kBits;
        static_assert(2 * kSwizzleSizeK == WarpShape::K && WarpShape::M % 8 == 0);

        const uint32_t row_offset = ctx.m_warp_offset();
        const uint32_t col_offset = ctx.k_warp_offset();

        smem_offset = row_offset * (kSwizzleBytes / 16);
        smem_offset += (col_offset % kSwizzleSizeK) * ElementA::kBits / 128;
        smem_offset += (col_offset / kSwizzleSizeK) * (BlockShape::M * kSwizzleBytes / 16);
        smem_offset = smem_offset * sizeof(int4);
    }

    CUDA_INLINE
    void zero_accum() {
        uint32_t *regs_c_ptr = regs_c_as_ptr();
        PRAGMA_UNROLL
        for (uint32_t i = 0; i < sizeof(regs_c) / 4; i++) {
            regs_c_ptr[i] = 0;
        };
    };

    CUDA_INLINE
    void transform_b(uint32_t buffer_id, uint32_t iter_id) {
        if constexpr (Ctx::kUseWgmmaSs || Ctx::kUseLdmatrixDequant) {
            return;
        } else if constexpr (kUseFusedE8m0Scale) {
            uint32_t *regs_b_ptr = reinterpret_cast<uint32_t *>(regs_b[buffer_id]);
            constexpr uint32_t kTransformIters = kUsePackedKLayout ? kNumKSlabs : WarpShape::N / 16;
            fused_dequant_for_mxfp4<ElementB, kTransformIters, true>(regs_qb[buffer_id], regs_b_ptr, arith.bs[buffer_id]);
        } else {
            if constexpr (ElementQB::kBits == 1 && kNumWarpShapeNSplits == 2) {
                regs_qb[buffer_id][0] = regs_qb[buffer_id][0] >> (ctx.warp_id() % 2 * (ElementA::kBits / 2));
            }

            constexpr uint32_t kTransformIters = kUsePackedKLayout ? kNumKSlabs : (WarpShape::N / (MmaShape::N / 4));
            PRAGMA_UNROLL
            for (uint32_t i = 0; i < kTransformIters; i++) {
                uint32_t *regs_b_ptr;
                if constexpr (kUsePackedKLayout) {
                    regs_b_ptr = reinterpret_cast<uint32_t *>(regs_b[buffer_id][0][i]);
                } else {
                    regs_b_ptr = reinterpret_cast<uint32_t *>(regs_b[buffer_id][i / kPackedKFactor][i % kPackedKFactor]);
                }
                uint32_t zp_index = kUsePackedKLayout ? iter_id : i;
                uint4 zp_vals = arith.prepare_zp_for_dequant(buffer_id, zp_index);
                if constexpr (!kUsePackedKLayout && kHasZeroPoint && !kIsFpZeroPoint) {
                    // Ordinary weights retain MMA's N-major mini-block order while
                    // dequantizing. Match the zero points before converting to RS order.
                    uint32_t tmp = zp_vals.y;
                    zp_vals.y = zp_vals.z;
                    zp_vals.z = tmp;
                }
                uint32_t *zp_vals_ptr = reinterpret_cast<uint32_t *>(&zp_vals);
                dequant<ElementQB, ElementB, kHasZeroPoint, kIsFpZeroPoint, kNumWarpShapeNSplits>(regs_qb[buffer_id], regs_b_ptr, i, zp_vals_ptr);
                if constexpr (!kUsePackedKLayout) {
                    uint32_t tmp = regs_b_ptr[1];
                    regs_b_ptr[1] = regs_b_ptr[2];
                    regs_b_ptr[2] = tmp;
                }
                arith.may_apply_bs_and_zp_on_b(regs_b_ptr, i, buffer_id);
            };
        }
    };

    template <bool kInPartialKBlock = false>
    CUDA_INLINE void issue(uint32_t stage_id, uint32_t iter_id) {
        static_assert(WarpShape::M == MmaShape::M);
        static_assert(kPartMmaShapeK == MmaShape::K);
        uint32_t buffer_id = iter_id % 2;

        const uint32_t smem_base = cast_smem_ptr_to_uint(&ctx.smem);
        const uint32_t stage_addr = smem_base + offsetof(SharedStorage, stages) + stage_id * sizeof(typename SharedStorage::StageStorage);
        const uint64_t stage_desc = make_wgmma_smem_desc<kSwizzleBytes>(stage_addr + smem_offset);
        constexpr uint32_t kItersPerHalf = kUsePackedKLayout ? 1 : kWarpIters;
        constexpr uint32_t kNumIters = kUsePackedKLayout ? 1 : (WarpShape::N / (MmaShape::N / 4) / kPackedKFactor);
        constexpr uint32_t kRunKLoop = (kUsePackedKLayout || Ctx::kUseWgmmaSsKBatch) ? kNumKSlabs : kPackedKFactor;

        uint32_t delta_m = kUsePackedKLayout ? iter_id : 0;
        uint32_t delta_j = final_regs_c_index() == 0 ? delta_m : 0;

        if constexpr (kInPartialKBlock) {
            const uint32_t first_k_slab = (kUsePackedKLayout || Ctx::kUseWgmmaSsKBatch) ? 0 : (iter_id % kItersPerHalf) * kPackedKFactor;
            if (ctx.k_warp_offset() + first_k_slab * kPartMmaShapeK >= kLastKBlockValidK) return;
        }

        fence_accumulators(delta_j);
        wgmma_fence();

        PRAGMA_UNROLL
        for (uint32_t k = 0; k < kRunKLoop; k++) {
            uint32_t k_slab = (kUsePackedKLayout || Ctx::kUseWgmmaSsKBatch) ? k : ((iter_id % kItersPerHalf) * kPackedKFactor + k);
            uint64_t desc = stage_desc;
            reinterpret_cast<uint32_t *>(&desc)[0] += (k_slab % 2) * 2 + (k_slab / 2) * BlockShape::M * 4;

            bool scale_d = true;
            if constexpr (ElementA::kBits != 16 && Ctx::kInputScaleGroupSize > 0) {
                scale_d = (k_slab * kPartMmaShapeK) % Ctx::kInputScaleGroupSize > 0;
            }
            if constexpr (!kUseFusedE8m0Scale && ElementA::kBits != 16 && Ctx::kWeightScaleGroupSize > 0) {
                scale_d = scale_d && (k_slab * kPartMmaShapeK) % Ctx::kWeightScaleGroupSize > 0;
            }

            PRAGMA_UNROLL
            for (uint32_t j = 0; j < kNumIters; j++) {
                if constexpr (Ctx::kUseWgmmaSs) {
                    static_assert(Ctx::kUseFlatWeight);
                    uint32_t row = ctx.n_warp_id() / 4 * (WarpShape::N * 4) + j * MmaShape::N;
                    if constexpr (Ctx::kUseWgmmaTmaNPermute) {
                        constexpr uint32_t kFragmentPlaneRows = BlockShape::N / WarpShape::N * 16;
                        row = ctx.n_warp_id() / 4 * MmaShape::N + j * kFragmentPlaneRows;
                    }
                    uint32_t col = ctx.k_warp_offset() + k_slab * kPartMmaShapeK;
                    uint32_t offset = (col * ElementQB::kBits / 128 * BlockShape::N + row) * 16;
                    const uint32_t b_addr = stage_addr + offsetof(typename SharedStorage::StageStorage, b);
                    uint32_t b_start = ((b_addr + offset) >> 4) & 0x3fff;
                    uint64_t b_desc = b_start | (uint64_t(BlockShape::N) << 16) | (uint64_t(8) << 32);
                    MmaOpClass::fma(desc, b_desc, regs_c[0][delta_j + j][0], scale_d);
                } else {
                    MmaOpClass::fma(desc, regs_b[buffer_id][j][k], regs_c[0][delta_j + j][0], scale_d);
                }
            }
        }

        wgmma_commit();
    }

    CUDA_INLINE
    void wait_and_promote(uint32_t stage_id, uint32_t iter_id) {
        constexpr uint32_t kNumIters = kUsePackedKLayout ? 1 : (WarpShape::N / (MmaShape::N / 4) / kPackedKFactor);
        constexpr uint32_t kRunKLoop = (kUsePackedKLayout || Ctx::kUseWgmmaSsKBatch) ? kNumKSlabs : kPackedKFactor;
        uint32_t delta_m = kUsePackedKLayout ? iter_id : 0;
        uint32_t delta_j = final_regs_c_index() == 0 ? delta_m : 0;
        wgmma_wait<0>();
        fence_accumulators(delta_j);

        if constexpr (Ctx::kWgmmaUseLateAS) {
            // Load AS only when this fragment's partial accumulators are promoted.
            constexpr bool kApplyWeightScaleOnC = !kUseFusedE8m0Scale && (Ctx::kIsGroupWeightScale || Ctx::kIsBlockWeightScale);
            const uint32_t k_end = (kUsePackedKLayout || Ctx::kUseWgmmaSsKBatch) ? WarpShape::K : (iter_id + 1) * kPartMmaShapeK;
            bool should_promote = k_end == WarpShape::K || k_end % Ctx::kInputScaleGroupSize == 0;
            if constexpr (kApplyWeightScaleOnC) should_promote |= k_end % Ctx::kWeightScaleGroupSize == 0;
            if (should_promote) {
                const uint32_t scale_iter = (kUsePackedKLayout || Ctx::kUseWgmmaSsKBatch) ? 0 : iter_id;
                S2RMemoryLoaderAS<Ctx> loader(ctx);
                loader.seek(m_scale_offset);
                loader.load(stage_id, arith.regs_as_as_ptr(iter_id % 2), scale_iter);
            }
        }

        PRAGMA_UNROLL
        for (uint32_t k = 0; k < kRunKLoop; k++) {
            PRAGMA_UNROLL
            for (uint32_t j = 0; j < kNumIters; j++) {
                arith.may_apply_as_and_bs_on_wgmma_c(regs_c_as_ptr(), j, k, iter_id, delta_m);
            }
        }
    };

    template <bool kInPartialKBlock = false>
    CUDA_INLINE void run(uint32_t stage_id, uint32_t iter_id) {
        issue<kInPartialKBlock>(stage_id, iter_id);
        wait_and_promote(stage_id, iter_id);
    }

    CUDA_INLINE void fence_accumulators(uint32_t delta_j) {
        constexpr uint32_t kNumIters = kUsePackedKLayout ? 1 : (WarpShape::N / (MmaShape::N / 4) / kPackedKFactor);
        PRAGMA_UNROLL
        for (uint32_t j = 0; j < kNumIters; j++) fence_regs(regs_c[0][delta_j + j][0]);
    }

    template <class T>
    CUDA_INLINE void fence_regs(T &regs) {
        PRAGMA_UNROLL
        for (uint32_t r = 0; r < sizeof(T) / 4; r++) {
            warpgroup_fence_operand(regs[r]);
        }
    };

    template <class T = uint32_t>
    CUDA_INLINE T *regs_qb_as_ptr(uint32_t buffer_id) {
        if constexpr (Ctx::kUseLdmatrixDequant || std::is_same<ElementB, ElementQB>::value) {
            return reinterpret_cast<T *>(regs_b[buffer_id]);
        } else {
            return reinterpret_cast<T *>(regs_qb[buffer_id]);
        };
    };

    template <class T = uint32_t>
    CUDA_INLINE T *regs_c_as_ptr(uint32_t buffer_id = 0) {
        return reinterpret_cast<T *>(regs_c[buffer_id]);
    };

    static constexpr uint32_t final_regs_c_index() {
        if constexpr (ElementA::kBits < 16 && Ctx::kInputScaleGroupSize > 0) return 1;
        if constexpr (ElementA::kBits < 16 && !kUseFusedE8m0Scale && (Ctx::kIsGroupWeightScale || Ctx::kIsBlockWeightScale)) return 1;
        return 0;
    };

    // Padded K adds nothing while padded weights are finite. Promoting kernels still need the padded
    // slabs: a scale group's first slab resets the partial accumulator.
    static constexpr bool should_skip_padded_k() { return PadShape::K > 0 && final_regs_c_index() == 0 && !Ctx::kUseStreamK && !Ctx::kUseWarpSpec; };

    template <class T = uint32_t>
    CUDA_INLINE T *final_regs_c_as_ptr() {
        return regs_c_as_ptr<T>(final_regs_c_index());
    };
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
    weight_repack_nk<4, 8, true, false, false, false, 0><<<dim3(N / 64, K / 64), 32>>>(raw, b, nullptr, N, K, N, K, 2);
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
    auto mapA = descriptor(a, CU_TENSOR_MAP_DATA_TYPE_UINT8, {K, M}, {K}, {64, 88}, CU_TENSOR_MAP_SWIZZLE_64B);
    auto mapB = descriptor(b, CU_TENSOR_MAP_DATA_TYPE_INT32, {32, N / 8, K / 32}, {128, N * 16}, {32, 32, 4});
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
