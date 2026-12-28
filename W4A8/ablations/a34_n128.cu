// SPDX-License-Identifier: Apache-2.0
// a34_n128 | a17_ctile | 固定整 CTA 写回，N 缩至一个计算组
// Humming 2c3631b, SM90a, CUDA 12.8.
// export H=third-party/humming/humming/include
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a --expt-relaxed-constexpr -I$H -o b W4A8/ablations/a34_n128.cu -lcublas -lcuda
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
#define HUMMING_NUM_THREADS 256
#define HUMMING_NUM_MATH_THREADS 128
#define HUMMING_NUM_LOAD_THREADS 128
#define HUMMING_CONSUMER_REGISTERS 232
#define HUMMING_SMEM_REUSE_MODE_ID 0

#define HUMMING_USE_UMMA_PIPELINE 0
#define HUMMING_BLOCK_SHAPE_M 88
#define HUMMING_BLOCK_SHAPE_N 128
#define HUMMING_BLOCK_SHAPE_K 128

// Inlined from humming/utils/storage.cuh

#include <humming/utils/base.cuh>

#if HUMMING_MMA_TYPE_ID == 2
#define IF_USE_UMMA(x) x
#else
#define IF_USE_UMMA(x)
#endif

// Conditional member macros: when the condition is false, the member is completely eliminated.

#if HUMMING_IS_GROUP_INPUT_SCALE && HUMMING_BLOCK_SHAPE_M % 128 == 0
#define HUMMING_UMMA_INPLACE_INPUT_SCALE 1
#else
#define HUMMING_UMMA_INPLACE_INPUT_SCALE 0
#endif

#if HUMMING_IS_GROUP_WEIGHT_SCALE && HUMMING_BLOCK_SHAPE_N >= 128 && HUMMING_BLOCK_SHAPE_K % (4 * HUMMING_WEIGHT_SCALE_GROUP_SIZE) == 0
#define HUMMING_UMMA_DIRECT_WEIGHT_SCALE 1
#else
#define HUMMING_UMMA_DIRECT_WEIGHT_SCALE 0
#endif

#if HUMMING_USE_UMMA_SS && HUMMING_USE_BLOCK_SCALED_MMA && \
    ((HUMMING_IS_GROUP_INPUT_SCALE && !HUMMING_UMMA_INPLACE_INPUT_SCALE) || (HUMMING_IS_GROUP_WEIGHT_SCALE && !HUMMING_UMMA_DIRECT_WEIGHT_SCALE))
#define IF_HAS_UMMA_SCALE_SCRATCH(x) x
#else
#define IF_HAS_UMMA_SCALE_SCRATCH(x)
#endif

#if HUMMING_HAS_INPUT_SCALE && HUMMING_INPUT_SCALE_GROUP_SIZE > 0
#define IF_HAS_STAGE_INPUT_SCALE(x) x
#else
#define IF_HAS_STAGE_INPUT_SCALE(x)
#endif

#if HUMMING_WEIGHT_SCALE_GROUP_SIZE > 0
#define IF_HAS_STAGE_WEIGHT_SCALE(x) x
#else
#define IF_HAS_STAGE_WEIGHT_SCALE(x)
#endif

#if HUMMING_HAS_ZERO_POINT && !HUMMING_IS_CHANNEL_WEIGHT_SCALE
#define IF_HAS_STAGE_ZERO_POINT(x) x
#else
#define IF_HAS_STAGE_ZERO_POINT(x)
#endif

#if HUMMING_HAS_ZERO_POINT && HUMMING_IS_CHANNEL_WEIGHT_SCALE
#define IF_HAS_CHANNEL_ZERO_POINT(x) x
#else
#define IF_HAS_CHANNEL_ZERO_POINT(x)
#endif

#if HUMMING_IS_CHANNEL_WEIGHT_SCALE
#define IF_HAS_CHANNEL_WEIGHT_SCALE(x) x
#else
#define IF_HAS_CHANNEL_WEIGHT_SCALE(x)
#endif

#if HUMMING_IS_CHANNEL_WEIGHT_SCALE_2
#define IF_HAS_CHANNEL_WEIGHT_SCALE_2(x) x
#else
#define IF_HAS_CHANNEL_WEIGHT_SCALE_2(x)
#endif

#if HUMMING_HAS_BIAS
#define IF_HAS_BIAS(x) x
#else
#define IF_HAS_BIAS(x)
#endif

#if (HUMMING_HAS_INPUT_SCALE && HUMMING_INPUT_SCALE_GROUP_SIZE == 0 && !HUMMING_IS_TENSOR_INPUT_SCALE) || \
    (HUMMING_MMA_TYPE_ID != 2 && HUMMING_HAS_INPUT_SCALE_2 && !HUMMING_IS_TENSOR_INPUT_SCALE_2)
#define IF_HAS_CHANNEL_INPUT_SCALE(x) x
#else
#define IF_HAS_CHANNEL_INPUT_SCALE(x)
#endif

#if HUMMING_IS_INDEXED_GEMM
#define IF_IS_INDEXED_GEMM(x) x
#else
#define IF_IS_INDEXED_GEMM(x)
#endif

#if HUMMING_IS_GROUPED_GEMM
#define IF_IS_GROUPED_GEMM(x) x
#else
#define IF_IS_GROUPED_GEMM(x)
#endif

#if HUMMING_IS_GROUPED_GEMM && HUMMING_RASTER_GROUP_M > 1
#define IF_USE_GROUPED_RASTER(x) x
#else
#define IF_USE_GROUPED_RASTER(x)
#endif

#if HUMMING_IS_GROUPED_CONTIGUOUS_GEMM
#define IF_IS_GROUPED_CONTIGUOUS_GEMM(x) x
#else
#define IF_IS_GROUPED_CONTIGUOUS_GEMM(x)
#endif

#if HUMMING_MMA_TYPE_ID == 2 || HUMMING_USE_WARP_SPEC || HUMMING_USE_TMA
#define IF_USE_MBARRIER(x) x
#else
#define IF_USE_MBARRIER(x)
#endif

#if HUMMING_USE_WARP_SPEC
#define IF_USE_WARP_SPEC(x) x
#else
#define IF_USE_WARP_SPEC(x)
#endif

template <class MmaOpClass,
          class BlockShape,
          class WarpShape,
          class ElementA,
          class ElementQB,
          class ElementBS,
          class LayerConfig,
          class ComputeConfig,
          class TuningConfig>
struct SharedStorage {
   private:
    static_assert(!ComputeConfig::kUseBatchInvariant || !TuningConfig::kUseStreamK);
    static_assert(!ComputeConfig::kUseBatchInvariant || BlockShape::K == WarpShape::K);

    static constexpr bool kUseBlockScaledMma = LayerConfig::kUseBlockScaledMma;
    static constexpr bool kHasInputScale = LayerConfig::kHasInputScale;
    static constexpr bool kHasInputScale2 = LayerConfig::kHasInputScale2;
    static constexpr bool kIsChannelInputScale = kHasInputScale && !LayerConfig::kIsGroupInputScale && !LayerConfig::kIsTensorInputScale;
    static constexpr bool kIsChannelInputScale2 = TuningConfig::kMmaType != MmaType::UMMA && kHasInputScale2 && !LayerConfig::kIsTensorInputScale2;
    static constexpr bool kIsGroupInputScale = kHasInputScale && LayerConfig::kIsGroupInputScale;
    static constexpr bool kHasChannelInputScale = kIsChannelInputScale || kIsChannelInputScale2;
    static constexpr bool kIsChannelWeightScale = LayerConfig::kIsChannelWeightScale;
    static constexpr bool kIsChannelWeightScale2 = LayerConfig::kIsChannelWeightScale2;
    static constexpr bool kIsGroupWeightScale = LayerConfig::kIsGroupWeightScale;
    static constexpr bool kIsBlockWeightScale = LayerConfig::kIsBlockWeightScale;
    static constexpr bool kIsGroupOrBlockWeightScale = kIsGroupWeightScale || kIsBlockWeightScale;
    static constexpr bool kHasZeroPoint = LayerConfig::kHasZeroPoint;
    static constexpr bool kIsFpZeroPoint = LayerConfig::kIsFpZeroPoint;
    static constexpr bool kIsIndexedGemm = ComputeConfig::kGemmType == GemmType::INDEXED;
    static constexpr bool kIsGroupedGemm =
        ComputeConfig::kGemmType == GemmType::GROUPED_CONTIGUOUS || ComputeConfig::kGemmType == GemmType::GROUPED_MASKED;

   public:
    static constexpr uint32_t kNumExperts = LayerConfig::kNumExperts;
    static constexpr uint32_t kNumStages = TuningConfig::kNumStages;
    static constexpr uint32_t kNumMathMbarriers = kNumStages + 1;
    static constexpr uint32_t kPartMmaShapeK = 256 / ElementA::kBits;
    static constexpr uint32_t kNumWarpsDimK = BlockShape::K / WarpShape::K;
    static constexpr uint32_t kMmaCTypeBits = MmaOpClass::kCTypeBits;
    static constexpr uint32_t M_WARPS = (BlockShape::M / WarpShape::M);
    static constexpr uint32_t kWarpReduceBuffers = kNumWarpsDimK <= 4 ? kNumWarpsDimK - 1 : kNumWarpsDimK / 2;
    static constexpr uint32_t kWarpReduceSize = M_WARPS * 16 * BlockShape::N * kMmaCTypeBits / 128 * kWarpReduceBuffers;
    static constexpr uint32_t kOutputRows = TuningConfig::kOutputChunkRows ? MIN(TuningConfig::kOutputChunkRows, BlockShape::M) : BlockShape::M;
    static constexpr uint32_t kNumOutputWarpgroups = M_WARPS * (BlockShape::N / WarpShape::N) / 4;
    static constexpr bool kUseWarpgroupOutput =
        false && TuningConfig::kMmaType == MmaType::WGMMA && kNumOutputWarpgroups > 1 && !TuningConfig::kOutputChunkRows;
    static constexpr uint32_t kNumStreamKLocksPerTile = kUseWarpgroupOutput ? kNumOutputWarpgroups : 1;
    static constexpr uint32_t kOutputTileRows = kUseWarpgroupOutput ? WarpShape::M : kOutputRows;
    static constexpr uint32_t kWarpgroupStoreColumns = M_WARPS == 1 ? WarpShape::N * 4 : 64;
    static constexpr uint32_t kOutputTileColumns =
        kUseWarpgroupOutput ? kWarpgroupStoreColumns
                            : (TuningConfig::kMmaType == MmaType::UMMA && TuningConfig::kOutputChunkRows ? 128 : BlockShape::N);
    static constexpr bool kUseDynamicOutputMap = TuningConfig::kUseTmaC && (kIsGroupedGemm || BlockShape::M % kOutputRows != 0);
    static constexpr uint32_t kOutputBuffers = TuningConfig::kMmaType == MmaType::UMMA && TuningConfig::kOutputChunkRows ? 2 : 1;
    static constexpr uint32_t kBlockOutputSize = kOutputBuffers * kOutputRows * BlockShape::N / 8;
    static constexpr uint32_t kNumZPBits = kIsFpZeroPoint ? 16 : MAX(4, static_next_power_of_2(ElementQB::kBits));

    static constexpr uint32_t kSmemStrideA = BlockShape::K * ElementA::kBits / 32 / 4;
    static constexpr uint32_t kSmemStrideB = BlockShape::N * kPartMmaShapeK * ElementQB::kBits / 32 / 4;
    static constexpr uint32_t kSmemStrideBS = BlockShape::N * ElementBS::kBits / 32 / 4;
    static constexpr uint32_t kSmemStrideBZP = BlockShape::N * kNumZPBits / 32 / 4;
    static constexpr uint32_t kSmemStrideBias = BlockShape::N * 16 / 32 / 4;

    static constexpr uint32_t kGroupSizeA = LayerConfig::kInputScaleGroupSize;
    static constexpr uint32_t kGroupSizeB = LayerConfig::kWeightScaleGroupSize;
    static constexpr uint32_t kNumGroupsA = kIsGroupInputScale ? CEIL_DIV(BlockShape::K, kGroupSizeA) : 0;
    static constexpr uint32_t kNumGroupsB = kIsGroupOrBlockWeightScale ? CEIL_DIV(BlockShape::K, kGroupSizeB) : 0;
    static constexpr uint32_t kScaleMAlignment = 4;
    static constexpr uint32_t kScaleBlockM = BlockShape::M + (kIsGroupedGemm ? kScaleMAlignment : 0);

    static constexpr uint32_t kStageSizeA = BlockShape::M / TuningConfig::kUmmaCtaGroupSize * kSmemStrideA;
    static constexpr bool kExpandUmmaWeight = TuningConfig::kUseUmmaSs && ElementA::kBits == 8 && ElementQB::kBits < 8;
    static constexpr uint32_t kWeightSmemBits = kExpandUmmaWeight ? 8 : ElementQB::kBits;
    // Expanded TMA coordinates are 128-element aligned; cover the leading K offset.
    static constexpr uint32_t kWeightKAlignment = BlockShape::K % 128 == 0 ? 128 : (BlockShape::K % 64 == 0 ? 64 : 32);
    static constexpr uint32_t kWeightStageK = kExpandUmmaWeight ? CEIL_DIV(BlockShape::K + 128 - kWeightKAlignment, 128) * 128 : BlockShape::K;
    static constexpr uint32_t kUmmaScaleWords = CEIL_DIV(BlockShape::K, 4 * LayerConfig::kMmaScaleGroupSize);
    static constexpr uint32_t kUmmaWeightScaleRows = MAX(BlockShape::N, 128);
    static constexpr bool kUseUmmaDirectWeightScale =
        TuningConfig::kUseUmmaSs && kIsGroupWeightScale && BlockShape::N >= 128 && BlockShape::K % (4 * MAX(1u, kGroupSizeB)) == 0;
    static constexpr uint32_t kUmmaWeightScaleScratchRows = kIsGroupWeightScale && !kUseUmmaDirectWeightScale ? kUmmaWeightScaleRows : 0;
    static constexpr uint32_t kUmmaInputScaleRows = CEIL_DIV(BlockShape::M, 128) * 128;
    static constexpr bool kHasRowMajorInputScale = kIsGroupInputScale && !ComputeConfig::kUseMMajorInputScale;
    static constexpr bool kHasWholeInputScaleWords = BlockShape::K % (4 * MAX(1u, kGroupSizeA)) == 0;
    static constexpr bool kUseUmmaRowMajorSmemInputScale =
        TuningConfig::kMmaType == MmaType::UMMA && kHasRowMajorInputScale && kHasWholeInputScaleWords;
    static constexpr bool kUseUmmaWideRowInputScale = kUseUmmaRowMajorSmemInputScale && kUmmaScaleWords < 4;
    static constexpr bool kUseUmmaInplaceInputScale = TuningConfig::kUseUmmaSs && kIsGroupInputScale && BlockShape::M % 128 == 0;
    static constexpr uint32_t kUmmaInputScaleScratchRows = kIsGroupInputScale && !kUseUmmaInplaceInputScale ? kUmmaInputScaleRows : 0;
    static constexpr uint32_t kStageSizeUmmaScales =
        TuningConfig::kUseUmmaSs && kUseBlockScaledMma ? kUmmaScaleWords * (kUmmaWeightScaleScratchRows + kUmmaInputScaleScratchRows) / 4 : 0;
    static constexpr uint32_t kWeightStageN = TuningConfig::kUseUmmaSs ? MAX(BlockShape::N, 128) : BlockShape::N;
    static constexpr uint32_t kStageSizeB = kWeightStageK * kWeightStageN * kWeightSmemBits / 128;
    static constexpr uint32_t kNumGroupsAStorage = CEIL_DIV(kNumGroupsA, 4) * 4;
    static constexpr uint32_t kBlockScaledStageSizeAS = CEIL_DIV(kNumGroupsAStorage * kScaleBlockM, sizeof(int4));
    static constexpr uint32_t kGroupStageSizeAS = kNumGroupsA * kScaleBlockM / 4;
    static constexpr uint32_t kPackedStageSizeAS = kUseBlockScaledMma ? kBlockScaledStageSizeAS : kGroupStageSizeAS;
    static constexpr uint32_t kStageSizeAS = kUseUmmaWideRowInputScale ? kScaleBlockM : kPackedStageSizeAS;
    static constexpr uint32_t kStageSizeBS = kUseBlockScaledMma && TuningConfig::kMmaType == MmaType::UMMA
                                                 ? CEIL_DIV(kNumGroupsB, 4) * MAX(BlockShape::N, 128) / 4
                                                 : kNumGroupsB * kSmemStrideBS;
    static constexpr uint32_t kStageSizeBZP = kNumGroupsB * kSmemStrideBZP;

    static constexpr uint32_t kChannelSizeAS = kHasChannelInputScale ? kScaleBlockM / 4 : 0;
    static constexpr uint32_t kChannelSizeBS = kIsChannelWeightScale ? kSmemStrideBS : 0;
    static constexpr uint32_t kChannelSizeBS2 = kIsChannelWeightScale2 ? kSmemStrideBias : 0;
    static constexpr uint32_t kChannelSizeBZP = (kIsChannelWeightScale && kHasZeroPoint) ? kSmemStrideBZP : 0;
    static constexpr uint32_t kBiasSize = LayerConfig::kHasBias ? kSmemStrideBias : 0;

    static constexpr uint32_t kStageBytesA = kStageSizeA * sizeof(int4);
    static constexpr uint32_t kStageBytesB = kStageSizeB * sizeof(int4);
    // TMA expansion reports the packed source bytes, not the padded SMEM bytes.
    static constexpr uint32_t kStageLoadBytesB = kWeightStageK * kWeightStageN * ElementQB::kBits / 8;
    static constexpr uint32_t kStageBytesAS = kStageSizeAS * sizeof(int4);
    // A row-major TMA box holds exactly the tile's rows, without the grouped padding rows.
    static constexpr uint32_t kStageTmaBytesAS = kUseUmmaRowMajorSmemInputScale ? kStageBytesAS / kScaleBlockM * BlockShape::M : kStageBytesAS;
    static constexpr uint32_t kStageBytesBS = kStageSizeBS * sizeof(int4);
    static constexpr uint32_t kStageBytesBZP = kStageSizeBZP * sizeof(int4);
    static constexpr uint32_t kChannelBytesAS = kChannelSizeAS * sizeof(int4);
    static constexpr uint32_t kChannelBytesBS = kChannelSizeBS * sizeof(int4);
    static constexpr uint32_t kChannelBytesBS2 = kChannelSizeBS2 * sizeof(int4);
    static constexpr uint32_t kChannelBytesBZP = kChannelSizeBZP * sizeof(int4);
    static constexpr uint32_t kBiasBytes = kBiasSize * sizeof(int4);

    static constexpr bool kUseWarpSpec = TuningConfig::kUseWarpSpec;
    struct StageStorage {
        alignas(1024) int4 a[kStageSizeA];
        alignas(LayerConfig::kUseRawWeight || LayerConfig::kUseFlatWeight ? 1024 : 128) int4 b[kStageSizeB];
        IF_HAS_STAGE_INPUT_SCALE(alignas(128) int4 as[kStageSizeAS];)
        IF_HAS_STAGE_WEIGHT_SCALE(alignas(128) int4 bs[kStageSizeBS];)
        IF_HAS_STAGE_ZERO_POINT(alignas(128) int4 bzp[kStageSizeBZP];)
        IF_HAS_UMMA_SCALE_SCRATCH(alignas(128) int4 umma_scales[kStageSizeUmmaScales];)
    };

    IF_HAS_CHANNEL_ZERO_POINT(alignas(128) int4 bzp_c[kChannelSizeBZP];)
    IF_HAS_CHANNEL_WEIGHT_SCALE(alignas(128) int4 bs_c[kChannelSizeBS];)
    IF_HAS_CHANNEL_WEIGHT_SCALE_2(alignas(128) int4 bs2_c[kChannelSizeBS2];)
    IF_HAS_BIAS(alignas(128) int4 bias[kBiasSize];)
    IF_HAS_CHANNEL_INPUT_SCALE(alignas(128) int4 as_c[kChannelSizeAS];)

    // Named because NVRTC before CUDA 12.8 drops anonymous structs nested in a union.
    struct ReduceStorage {
#if defined(HUMMING_SMEM_REUSE_MODE_ID) && HUMMING_SMEM_REUSE_MODE_ID != 2
        StageStorage skipped_stages[kNumStages - (HUMMING_SMEM_REUSE_MODE_ID == 1)];
#endif
        alignas(128) int4 data[MAX(kWarpReduceSize, kBlockOutputSize)];
    };

    union alignas(1024) {
        StageStorage stages[kNumStages];
        ReduceStorage reduce;
    };

    IF_IS_INDEXED_GEMM(uint32_t rd_row_index[BlockShape::M];)
    IF_IS_INDEXED_GEMM(uint32_t wr_row_index[BlockShape::M];)
#if HUMMING_USE_WARP_SPEC
    IF_IS_INDEXED_GEMM(uint32_t rd_row_index_next[BlockShape::M];)
    IF_IS_INDEXED_GEMM(uint32_t wr_row_index_next[BlockShape::M];)
#endif

#if HUMMING_IS_GROUPED_GEMM || (HUMMING_USE_TMA_C && HUMMING_OUTPUT_CHUNK_ROWS > 0 && HUMMING_BLOCK_SHAPE_M % HUMMING_OUTPUT_CHUNK_ROWS != 0 && \
                                HUMMING_OUTPUT_CHUNK_ROWS < HUMMING_BLOCK_SHAPE_M)
    CUtensorMap tensor_map_buffer[1];
#endif
    IF_IS_GROUPED_GEMM(uint32_t expert_tokens[kNumExperts];)
    IF_USE_GROUPED_RASTER(uint32_t expert_m_block_offset[kNumExperts + 1];)
    IF_IS_GROUPED_GEMM(uint32_t total_m_blocks[1];)
    IF_IS_GROUPED_CONTIGUOUS_GEMM(uint32_t expert_offset[kNumExperts + 1];)

    IF_USE_MBARRIER(alignas(128) uint64_t load_mbar[kNumStages + 2];)
    IF_USE_WARP_SPEC(uint64_t math_mbar[kNumMathMbarriers];)
    IF_USE_UMMA(uint64_t umma_accumulator_ready;)
    IF_USE_UMMA(uint64_t umma_accumulator_free;)
#if HUMMING_USE_UMMA_SS
    IF_IS_INDEXED_GEMM(uint64_t umma_row_index_free[2];)
#endif
    IF_USE_UMMA(uint32_t umma_tmem_col;)
    IF_USE_UMMA(uint64_t umma_operand_ready[kNumStages];)
    IF_USE_UMMA(uint64_t umma_operand_free[MAX(kNumStages, 4)];)
    IF_USE_UMMA(uint64_t umma_weight_ready[kNumStages];)
    IF_USE_UMMA(union {
        uint64_t umma_weight_free[kNumStages];
        uint64_t umma_input_scale_ready[kNumStages];
    };)
};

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
    static constexpr auto kNumThreads = 256u;
    static constexpr auto kNumMathThreads = 128u;
    static constexpr auto kNumLoadThreads = 128u;
    static constexpr auto kConsumerRegisters = 232u;
    static constexpr auto kSmemReuseModeId = 0u;
    static constexpr bool kUseNativeLdmatrixDequant = false;
};

using SharedStorageType = SharedStorage<MmaOpClass,
                                        Shape<88, 128, 128>,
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
                                Shape<88, 128, 128>,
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
    printf("%s M=%d N=%d K=%d grid=%d threads=256 smem=%d case=%s\n", prop.name, M, N, K, Grid, Smem, argv[1]);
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
    auto mapB = descriptor(b, CU_TENSOR_MAP_DATA_TYPE_INT32, {32, N / 8, K / 32}, {128, N * 16}, {32, 16, 4});
    auto mapS = descriptor(bs, CU_TENSOR_MAP_DATA_TYPE_UINT8, {16, N / 16, K / 32, 1}, {16, N, N * K / 32}, {16, 8, 4, 1});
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
