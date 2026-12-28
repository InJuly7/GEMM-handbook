// SPDX-License-Identifier: Apache-2.0
// a35_asvec | s20_lop | token 尺度从 128 位改为四次 32 位载入
// Humming 2c3631b, SM90a, CUDA 12.8.
// export H=third-party/humming/humming/include
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a --expt-relaxed-constexpr -I$H -o b W4A8/ablations/a35_asvec.cu -lcublas -lcuda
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
#define G2SMemoryLoaderAS DefaultG2SMemoryLoaderAS
#include <humming/memory/g2s_loader/loader_as.cuh>
#undef G2SMemoryLoaderAS
// Inlined from humming/memory/g2s_loader/loader_as.cuh
template <class Ctx, bool kSecondary = false>
class G2SMemoryLoaderAS {
   private:
    using SharedStorage = typename Ctx::SharedStorage;
    using ProblemShape = typename Ctx::ProblemShape;
    using BlockShape = typename Ctx::BlockShape;
    using PadShape = typename Ctx::PadShape;
    using ElementA = typename Ctx::ElementA;

    static constexpr bool kUseBlockScaledMma = Ctx::kUseBlockScaledMma;
    static constexpr bool kUseWarpSpec = Ctx::kUseWarpSpec;
    static constexpr bool kUseCpAsync = Ctx::kUseCpAsync;
    static constexpr bool kIsIndexedGemm = Ctx::kIsIndexedGemm;
    static constexpr bool kIsGroupedGemm = Ctx::kIsGroupedGemm;

    static constexpr bool kSplitAsyncLoads = Ctx::kUseUmmaSplitLoads && Ctx::kUseUmmaAsyncActivationLoads;
    static constexpr uint32_t kNumLoadThreads = kSplitAsyncLoads ? Ctx::kNumLoadThreads - 32 : Ctx::kNumLoadThreads;
    static constexpr uint32_t kLoadThreadOffset = Ctx::kLoadThreadOffset;

    static constexpr bool kConfiguredInputScale = kSecondary ? Ctx::kHasInputScale2 : Ctx::kHasInputScale;
    static constexpr bool kIsTensorScale = kSecondary ? Ctx::kIsTensorInputScale2 : Ctx::kIsTensorInputScale;
    static constexpr bool kHasInputScale = kConfiguredInputScale && !kIsTensorScale;
    static constexpr bool kIsChannelScale = kHasInputScale && (kSecondary || !Ctx::kIsGroupInputScale);
    static constexpr bool kIsGroupScale = kHasInputScale && !kSecondary && Ctx::kIsGroupInputScale;
    static constexpr bool kUseMxScale = kUseBlockScaledMma && kIsGroupScale;
    static constexpr bool kMMajorInputScale = Ctx::kUseMMajorInputScale && kIsGroupScale;
    static_assert(!kMMajorInputScale || !kIsIndexedGemm);
    static constexpr bool kConfiguredUseTma = kSecondary ? Ctx::kUseTmaAS2 : Ctx::kUseTmaAS;
    static constexpr bool kUseTma = kConfiguredUseTma && kHasInputScale && !kIsIndexedGemm;
    static_assert(!kConfiguredUseTma || !kIsTensorScale);
    static_assert(!kUseTma || kMMajorInputScale || kIsChannelScale || kUseBlockScaledMma);
    static constexpr bool kUseRowMajorTma = kUseTma && kUseMxScale && !kMMajorInputScale;
    static_assert(!kUseRowMajorTma || SharedStorage::kUseUmmaRowMajorSmemInputScale);
    static constexpr uint32_t kGroupSize = kIsGroupScale ? Ctx::kInputScaleGroupSize : ProblemShape::K;

    // The unpadded K may end in a partial group; columns past it are zero-filled.
    static constexpr uint32_t kPartMmaShapeK = 256 / ElementA::kBits;
    static constexpr uint32_t kProblemNumGroups = CEIL_DIV(ProblemShape::K - PadShape::K, kGroupSize);
    // Per-token scales have one value per row, even when a CTA extends beyond K.
    static constexpr uint32_t kNumGroups = kIsGroupScale ? CEIL_DIV(BlockShape::K, kGroupSize) : 1;
    static constexpr uint32_t kMxScaleVec = kPartMmaShapeK / kGroupSize;
    static constexpr uint32_t kLoadsPerGroup = kUseMxScale ? MAX(1u, 4 / kNumGroups) : CEIL_DIV(kGroupSize, BlockShape::K);
    static constexpr uint32_t kRowLoadIters = CEIL_DIV(BlockShape::M, kNumLoadThreads);
    static constexpr uint32_t kScaleMAlignment = 4;
    static constexpr uint32_t kScaleBlockM = BlockShape::M + (kIsGroupedGemm ? kScaleMAlignment : 0);
    static constexpr uint32_t kScaleBlockMVecs = kScaleBlockM / kScaleMAlignment;
    static_assert(BlockShape::M % kScaleMAlignment == 0);
    // A TMA box holds at most 256 elements per dimension: wider M-major tiles use 64-bit elements.
    static constexpr bool kUseWideTmaElements = kUseTma && kUseMxScale && kMMajorInputScale && kScaleBlockM > 256;
    static_assert(!kUseTma || kScaleBlockM <= 256 || kUseMxScale);

    // One uint4 gather per routed row covers four single-group stages. Stream-K is
    // excluded so every tile starts on a vector boundary; the plain smem stores
    // rely on the CTA barrier of the non-mbarrier pipeline.
    static constexpr bool kUseIndexedScaleCache = kIsIndexedGemm && kIsGroupScale && !kUseMxScale && Ctx::kWgmmaUseLateAS && !Ctx::kUseMBarrier &&
                                                  !Ctx::kUseStreamK && kNumGroups == 1 && kProblemNumGroups % 4 == 0;

    // Each vector must also fit the unpadded scale row's alignment.
    static constexpr uint32_t kLoadBytes = MIN(get_max_load_bytes(kNumGroups * 4), get_max_load_bytes(kProblemNumGroups * 4));
    using LoadType = typename LoadTypeChooser<kLoadBytes>::Type;

    template <typename T>
    CUDA_INLINE void load_scale(const T *source, uint32_t destination_addr, bool is_valid_column, bool is_valid_row) {
        // The final CTA can extend beyond the input even without explicit padding.
        if constexpr ((ProblemShape::K - PadShape::K) % BlockShape::K != 0 && kIsGroupScale) {
            if constexpr (kUseCpAsync)
                legacy_load_zfill_pred<true>(source, destination_addr, is_valid_column, is_valid_row);
            else if (is_valid_row)
                legacy_load_zfill<false>(source, destination_addr, is_valid_column);
        } else {
            legacy_load_pred<kUseCpAsync>(source, destination_addr, is_valid_row);
        }
    }

    CUDA_INLINE uint32_t get_async_load_thread_id() const { return ctx.load_thread_id() - (kSplitAsyncLoads ? 32 : 0); }

   public:
    Ctx &ctx;
    const CUtensorMap *tensor_map_ptr;
    const uint32_t *gmem_ptr_raw;
    const uint32_t *gmem_ptr;

    uint32_t shape_m;
    uint32_t total_shape_m;
    uint32_t block_shape_m;
    uint32_t row_offset;
    uint32_t load_row_offset;
    uint32_t load_row_index[kRowLoadIters];
    uint32_t col_offset = 0;
    uint32_t counter = 0;
    uint4 indexed_scale_cache[kRowLoadIters];

    CUDA_INLINE
    G2SMemoryLoaderAS(Ctx &ctx)
        : ctx(ctx), shape_m(ctx.params.shape_m), total_shape_m(CEIL_DIV(ctx.params.shape_m, kScaleMAlignment) * kScaleMAlignment) {
        const void *ptr = kSecondary ? ctx.params.as2 : ctx.params.as;
        if constexpr (kUseTma) {
            tensor_map_ptr = reinterpret_cast<const CUtensorMap *>(ptr);
        } else {
            gmem_ptr_raw = reinterpret_cast<const uint32_t *>(ptr);
        }
    }

    template <bool kShouldAdvance = true>
    CUDA_INLINE void load_at(uint32_t smem_addr, void *mbar_ptr) {
        counter = kLoadsPerGroup != 1 ? (counter + 1) % kLoadsPerGroup : 0;
        if constexpr (kSplitAsyncLoads && !kUseTma) {
            if (ctx.load_thread_id() < 32) {
                if constexpr (kShouldAdvance) advance();
                return;
            }
        }
        if constexpr (kUseMxScale) {
            if constexpr (kUseTma)
                load_mx_tma(smem_addr, mbar_ptr);
            else if constexpr (kMMajorInputScale)
                load_mx_legacy_m_major(smem_addr);
            else if constexpr (SharedStorage::kUseUmmaRowMajorSmemInputScale)
                load_mx_legacy_row_major(smem_addr);
            else
                load_mx_legacy(smem_addr);
        } else if constexpr (kUseTma)
            load_tma(smem_addr, mbar_ptr);
        else if constexpr (kUseIndexedScaleCache)
            load_legacy_indexed_cached(smem_addr);
        else
            load_legacy(smem_addr);
        if constexpr (kShouldAdvance) advance();
    }

    template <bool kShouldAdvance = true>
    CUDA_INLINE void load(uint32_t stage_id, void *mbar_ptr) {
        load_at<kShouldAdvance>(ctx.smem_stage_as_addr(stage_id), mbar_ptr);
    }

    CUDA_INLINE void load_channel(void *mbar_ptr) {
        if constexpr (kIsChannelScale) {
            load_at<false>(ctx.smem_channel_as_addr(), mbar_ptr);
        }
    }

    CUDA_INLINE void load_mx_legacy_row_major(uint32_t smem_addr) {
        constexpr uint32_t kRowWords = BlockShape::K / (sizeof(uint32_t) * kGroupSize);
        constexpr uint32_t kGmemStrideWords = CEIL_DIV(kProblemNumGroups, 4);
        constexpr bool kHasAlignedRows = kGmemStrideWords % 4 == 0;
        constexpr bool kUseWideRows = SharedStorage::kUseUmmaWideRowInputScale;
        constexpr uint32_t kSlotWords = kUseWideRows ? 4 : kRowWords;
        constexpr uint32_t kLoadWords = kHasAlignedRows && kSlotWords % 4 == 0 ? 4 : 1;
        using RowLoadType = typename LoadTypeChooser<kLoadWords * 4>::Type;
        // cp.async bypasses L1 only for 16-byte loads: load the aligned vector holding this stage.
        const uint32_t vector_word = kUseWideRows ? (col_offset / 4) % 4 : 0;
        const uint32_t source_shift = kLoadWords == 4 ? vector_word : 0;
        const uint32_t slot_shift = kLoadWords == 4 ? 0 : vector_word;
        constexpr uint32_t kRowLoads = (kLoadWords == 4 ? kSlotWords : kRowWords) / kLoadWords;
        PRAGMA_UNROLL
        for (uint32_t i = 0; i < kRowLoadIters; i++) {
            uint32_t row = i * kNumLoadThreads + get_async_load_thread_id();
            uint32_t source_row = kIsIndexedGemm ? load_row_index[i] : row;
            bool is_valid_row = kIsIndexedGemm ? (row < BlockShape::M && source_row < shape_m) : (row < block_shape_m);
            const uint32_t *source_words = gmem_ptr + source_row * kGmemStrideWords - source_shift;
            const uint32_t slot_addr = smem_addr + (row * kSlotWords + slot_shift) * sizeof(uint32_t);
            const auto *source = reinterpret_cast<const RowLoadType *>(source_words);
            PRAGMA_UNROLL
            for (uint32_t part = 0; part < kRowLoads; part++) {
                uint32_t word = col_offset / 4 - source_shift + part * kLoadWords;
                load_scale(source + part, slot_addr + part * sizeof(RowLoadType), word * 4 < kProblemNumGroups, is_valid_row);
            }
        }
    }

    CUDA_INLINE void load_mx_legacy(uint32_t smem_addr) {
        uint32_t thread_id = get_async_load_thread_id();
        const uint32_t *gmem_ptr_load = reinterpret_cast<const uint32_t *>(gmem_ptr);

        constexpr uint32_t kNumRows = CEIL_DIV(BlockShape::K / kPartMmaShapeK * kMxScaleVec, 4);
        constexpr uint32_t kMxGmemStride = CEIL_DIV(kProblemNumGroups, 4);
        constexpr uint32_t kNumInts = BlockShape::M * kNumRows;

        if constexpr (kNumInts <= kNumLoadThreads) {
            uint32_t logical_offset = thread_id;
            uint32_t smem_row = logical_offset / BlockShape::M;
            uint32_t smem_col = logical_offset % BlockShape::M;
            uint32_t smem_offset = smem_row * kScaleBlockM + smem_col;

            uint32_t gmem_row = smem_col;
            if constexpr (kIsIndexedGemm) gmem_row = ctx.get_rd_row_index()[smem_col];
            uint32_t gmem_col = smem_row;
            uint32_t gmem_offset = gmem_row * kMxGmemStride + gmem_col;
            uint32_t row_bound = kIsIndexedGemm ? shape_m : block_shape_m;
            uint32_t pred = logical_offset < kNumInts && gmem_row < row_bound;

            bool is_valid_column = (col_offset / 4 + gmem_col) * 4 < kProblemNumGroups;
            load_scale(gmem_ptr_load + gmem_offset, smem_addr + smem_offset * sizeof(uint32_t), is_valid_column, pred);
        } else {
            PRAGMA_UNROLL
            for (uint32_t i = 0; i < kNumRows; i++) {
                PRAGMA_UNROLL
                for (uint32_t j = 0; j < CEIL_DIV(BlockShape::M, kNumLoadThreads); j++) {
                    uint32_t m_index = j * kNumLoadThreads + thread_id;
                    uint32_t gmem_row = kIsIndexedGemm ? load_row_index[j] : m_index;
                    uint32_t gmem_offset = gmem_row * kMxGmemStride + i;
                    uint32_t smem_offset = i * kScaleBlockM + m_index;
                    uint32_t row_bound = kIsIndexedGemm ? shape_m : block_shape_m;
                    uint32_t pred = gmem_row < row_bound;

                    bool is_valid_column = (col_offset / 4 + i) * 4 < kProblemNumGroups;
                    load_scale(gmem_ptr_load + gmem_offset, smem_addr + smem_offset * sizeof(uint32_t), is_valid_column, pred);
                }
            }
        }
    }

    CUDA_INLINE void load_mx_legacy_m_major(uint32_t smem_addr) {
        uint32_t thread_id = get_async_load_thread_id();
        const int4 *gmem_ptr_load = reinterpret_cast<const int4 *>(gmem_ptr);
        constexpr uint32_t kNumRows = CEIL_DIV(BlockShape::K / kPartMmaShapeK * kMxScaleVec, 4);
        uint32_t total_shape_m_vecs = total_shape_m / kScaleMAlignment;
        uint32_t load_shape_m = load_row_offset < total_shape_m ? MIN(total_shape_m - load_row_offset, kScaleBlockM) : 0;
        PRAGMA_UNROLL
        for (uint32_t r = 0; r < kNumRows; r++) {
            PRAGMA_UNROLL
            for (uint32_t i = 0; i < CEIL_DIV(kScaleBlockMVecs, kNumLoadThreads); i++) {
                uint32_t m_vec = i * kNumLoadThreads + thread_id;
                uint32_t gmem_offset = r * total_shape_m_vecs + m_vec;
                uint32_t smem_offset = r * kScaleBlockMVecs + m_vec;
                load_scale(gmem_ptr_load + gmem_offset,
                           smem_addr + smem_offset * sizeof(int4),
                           (col_offset / 4 + r) * 4 < kProblemNumGroups,
                           m_vec < kScaleBlockMVecs && m_vec * kScaleMAlignment < load_shape_m);
            }
        }
    }

    CUDA_INLINE void load_tma(uint32_t smem_addr, void *mbar_ptr) {
        static_assert(!kIsIndexedGemm && (kMMajorInputScale || kIsChannelScale));
        constexpr uint32_t kLoadThread = Ctx::kUseUmmaSplitLoads && !kIsChannelScale ? 32 : 0;
        if (ctx.load_thread_id() == kLoadThread) {
            if constexpr (kIsChannelScale)
                tma_load_1d(tensor_map_ptr, smem_addr, mbar_ptr, load_row_offset);
            else
                tma_load_2d<>(tensor_map_ptr, smem_addr, mbar_ptr, load_row_offset, col_offset);
        }
    }

    CUDA_INLINE uint32_t m_major_tma_row() { return kUseWideTmaElements ? load_row_offset / 2 : load_row_offset; }

    CUDA_INLINE uint32_t row_major_tma_column() { return SharedStorage::kUseUmmaWideRowInputScale ? col_offset / 16 * 4 : col_offset / 4; }

    CUDA_INLINE void load_mx_tma(uint32_t smem_addr, void *mbar_ptr) {
        static_assert(!kIsIndexedGemm);
        constexpr uint32_t kLoadThread = Ctx::kUseUmmaSplitLoads ? 32 : 0;
        if (ctx.load_thread_id() != kLoadThread) return;
        if constexpr (kMMajorInputScale)
            tma_load_2d<>(tensor_map_ptr, smem_addr, mbar_ptr, m_major_tma_row(), col_offset / 4);
        else
            tma_load_2d<>(tensor_map_ptr, smem_addr, mbar_ptr, row_major_tma_column(), load_row_offset);
    }

    CUDA_INLINE void prefetch_tma() {
        if constexpr (kUseTma) {
            if (ctx.load_thread_id() == 0) {
                if constexpr (kUseRowMajorTma)
                    tma_prefetch_2d(tensor_map_ptr, row_major_tma_column(), load_row_offset);
                else if constexpr (kUseMxScale)
                    tma_prefetch_2d(tensor_map_ptr, m_major_tma_row(), col_offset / 4);
                else if constexpr (kIsChannelScale)
                    tma_prefetch_1d(tensor_map_ptr, load_row_offset);
                else
                    tma_prefetch_2d(tensor_map_ptr, load_row_offset, col_offset);
            }
        }
    }

    CUDA_INLINE void load_legacy_indexed_cached(uint32_t smem_addr) {
        uint32_t thread_id = get_async_load_thread_id();
        const uint32_t component = col_offset % 4;
        PRAGMA_UNROLL
        for (uint32_t i = 0; i < kRowLoadIters; i++) {
            uint32_t row = i * kNumLoadThreads + thread_id;
            uint32_t source_row = load_row_index[i];
            if (row < BlockShape::M && source_row < shape_m) {
                if (component == 0) {
                    const auto *source = reinterpret_cast<const uint4 *>(gmem_ptr + source_row * kProblemNumGroups);
                    if constexpr ((ProblemShape::K - PadShape::K) % BlockShape::K != 0)
                        indexed_scale_cache[i] = col_offset < kProblemNumGroups ? *source : uint4{};
                    else
                        indexed_scale_cache[i] = *source;
                }
                const uint4 v = indexed_scale_cache[i];
                uint32_t val = component == 0 ? v.x : component == 1 ? v.y : component == 2 ? v.z : v.w;
                st_shared_val<uint32_t>(smem_addr + row * sizeof(uint32_t), val);
            }
        }
    }

    CUDA_INLINE void load_legacy(uint32_t smem_addr) {
        uint32_t thread_id = get_async_load_thread_id();
        if constexpr (!kIsIndexedGemm && (kMMajorInputScale || kIsChannelScale)) {
            constexpr uint32_t kWindowNumGroups = kMMajorInputScale ? kNumGroups : 1;
            const uint32_t total_shape_m_vecs = total_shape_m / kScaleMAlignment;
            const int4 *gmem_ptr_load = reinterpret_cast<const int4 *>(gmem_ptr);

            PRAGMA_UNROLL
            for (uint32_t g = 0; g < kWindowNumGroups; g++) {
                PRAGMA_UNROLL
                for (uint32_t i = 0; i < CEIL_DIV(kScaleBlockMVecs, kNumLoadThreads); i++) {
                    uint32_t m_vec = i * kNumLoadThreads + thread_id;
                    if (m_vec < kScaleBlockMVecs) {
                        uint32_t global_row = load_row_offset + m_vec * kScaleMAlignment;
                        uint32_t gmem_offset = m_vec + (kMMajorInputScale ? g * total_shape_m_vecs : 0);
                        uint32_t smem_offset = g * kScaleBlockMVecs + m_vec;
                        PRAGMA_UNROLL
                        for (int j = 0; j < 4; ++j)
                            load_scale(reinterpret_cast<const unsigned *>(gmem_ptr_load + gmem_offset) + j,
                                       smem_addr + smem_offset * 16 + j * 4,
                                       col_offset + g < kProblemNumGroups,
                                       global_row + j < total_shape_m);
                    }
                }
            }
        } else {
            constexpr uint32_t kSmemStride = kNumGroups / (sizeof(LoadType) / 4);
            constexpr uint32_t kGmemStride = kProblemNumGroups / (sizeof(LoadType) / 4);

            PRAGMA_UNROLL
            for (uint32_t i = 0; i < CEIL_DIV(BlockShape::M, kNumLoadThreads); i++) {
                PRAGMA_UNROLL
                for (uint32_t j = 0; j < kSmemStride; j++) {
                    uint32_t smem_offset = (i * kNumLoadThreads + thread_id) * kSmemStride + j;
                    uint32_t smem_row = smem_offset / kSmemStride;
                    uint32_t smem_col = smem_offset % kSmemStride;

                    uint32_t gmem_row = kIsIndexedGemm ? load_row_index[i] : smem_row;
                    uint32_t gmem_offset = gmem_row * kGmemStride + smem_col;

                    const LoadType *gmem_ptr_load = reinterpret_cast<const LoadType *>(gmem_ptr);
                    bool pred = kIsIndexedGemm ? (gmem_row < shape_m) : (smem_row < block_shape_m);
                    bool is_valid_column = col_offset + smem_col * (sizeof(LoadType) / 4) < kProblemNumGroups;
                    load_scale(gmem_ptr_load + gmem_offset, smem_addr + smem_offset * sizeof(LoadType), is_valid_column, pred);
                }
            }
        }
    }

    CUDA_INLINE
    void advance() {
        if (kIsGroupScale && (kLoadsPerGroup == 1 || counter == 0)) {
            col_offset += kUseMxScale ? CEIL_DIV(kNumGroups, 4) * 4 : kNumGroups;
            if constexpr (!kUseTma) {
                if constexpr (kUseMxScale) {
                    if constexpr (kMMajorInputScale)
                        gmem_ptr += CEIL_DIV(kNumGroups, 4) * total_shape_m;
                    else
                        gmem_ptr += CEIL_DIV(kNumGroups, 4);
                } else if constexpr (kMMajorInputScale) {
                    gmem_ptr += kNumGroups * total_shape_m;
                } else {
                    gmem_ptr += kNumGroups;
                }
            }
        }
    }

    CUDA_INLINE
    void seek(uint32_t, uint32_t m_block_id, uint32_t k_block_id, uint32_t current_shape_m, uint32_t m_offset) {
        // A previous tile may end before its last scale group is complete.
        counter = kUseMxScale ? 0 : k_block_id % kLoadsPerGroup;
        if constexpr (kIsGroupScale) {
            if constexpr (BlockShape::K >= kGroupSize) {
                col_offset = k_block_id * kNumGroups;
            } else {
                col_offset = (k_block_id * BlockShape::K) / kGroupSize;
            }
        } else {
            col_offset = 0;
        }

        if constexpr (kIsGroupedGemm) {
            shape_m = current_shape_m;
            row_offset = m_offset;
        } else {
            row_offset = m_block_id * BlockShape::M;
        }
        block_shape_m = row_offset < shape_m ? MIN(shape_m - row_offset, BlockShape::M) : 0;
        if constexpr (!kIsIndexedGemm && (kMMajorInputScale || kIsChannelScale)) {
            load_row_offset = row_offset - row_offset % kScaleMAlignment;
        } else {
            load_row_offset = row_offset;
        }

        if constexpr (!kIsIndexedGemm) {
            if constexpr (kUseMxScale) {
                if constexpr (!kUseTma) {
                    if constexpr (kMMajorInputScale)
                        gmem_ptr = gmem_ptr_raw + ((col_offset / 4) * total_shape_m + MIN(load_row_offset, total_shape_m));
                    else
                        gmem_ptr = gmem_ptr_raw + (row_offset * CEIL_DIV(kProblemNumGroups, 4) + col_offset / 4);
                }
            } else if constexpr (kUseTma) {
                // tma loads via tensor map; gmem_ptr unused
            } else if constexpr (kMMajorInputScale) {
                gmem_ptr = gmem_ptr_raw + (col_offset * total_shape_m + MIN(load_row_offset, total_shape_m));
            } else if constexpr (kIsChannelScale) {
                gmem_ptr = gmem_ptr_raw + MIN(load_row_offset, shape_m);
            } else {
                gmem_ptr = gmem_ptr_raw + ((row_offset * kProblemNumGroups) + col_offset);
            }
        } else {
            gmem_ptr = gmem_ptr_raw + (kUseMxScale ? col_offset / 4 : col_offset);
            if constexpr (kSplitAsyncLoads)
                if (ctx.load_thread_id() < 32) return;

            PRAGMA_UNROLL
            for (uint32_t i = 0; i < kRowLoadIters; i++) {
                uint32_t smem_row = i * kNumLoadThreads + get_async_load_thread_id();
                load_row_index[i] = smem_row < BlockShape::M ? ctx.get_rd_row_index()[smem_row] : shape_m;
            }
        }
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
    auto mapA = descriptor(a, CU_TENSOR_MAP_DATA_TYPE_UINT8, {K, M}, {K}, {128, 88}, CU_TENSOR_MAP_SWIZZLE_128B);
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
