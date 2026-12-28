// SPDX-License-Identifier: Apache-2.0
// a14_bslayout | a13_bsvec | 取消尺度的 N 维预排
// Humming 2c3631b, SM90a, CUDA 12.8.
// export H=third-party/humming/humming/include
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a --expt-relaxed-constexpr -I$H -o b W4A8/ablations/a14_bslayout.cu -lcublas -lcuda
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
#define S2RMemoryLoaderBS DefaultS2RMemoryLoaderBS
#include <humming/memory/s2r_loader/loader_bs.cuh>
#undef S2RMemoryLoaderBS
// Inlined from humming/memory/s2r_loader/loader_bs.cuh
template <class Ctx>
class S2RMemoryLoaderBS {
   private:
    using BlockShape = typename Ctx::BlockShape;
    using WarpShape = typename Ctx::WarpShape;
    using ElementA = typename Ctx::ElementA;
    using ElementBS = typename Ctx::ElementBS;

    static constexpr bool kUseWgmma = Ctx::kUseWgmma;
    static constexpr bool kUseMxmma = Ctx::kUseMxmma;
    static constexpr bool kIsChannel = Ctx::kIsChannelWeightScale;
    static constexpr bool kIsBlock = Ctx::kIsBlockWeightScale;
    static constexpr bool kUseFusedE8m0Scale = Ctx::kUseFusedE8m0Scale;
    static constexpr uint32_t kGroupSize = Ctx::kWeightScaleGroupSize > 0 ? Ctx::kWeightScaleGroupSize : BlockShape::K;
    static constexpr uint32_t kGroupSizeN = Ctx::kWeightScaleGroupSizeN;
    static constexpr uint32_t kPartMmaShapeK = Ctx::kPartMmaShapeK;
    static constexpr uint32_t M_WARPS = Ctx::M_WARPS;
    static constexpr uint32_t N_WARPS = Ctx::N_WARPS;
    static constexpr uint32_t kSmemStride = BlockShape::N * ElementBS::kBits / 32 / 4;
    static constexpr uint32_t kScaleVec = kPartMmaShapeK / kGroupSize;

    static constexpr bool kHasDynamicWarpGroup = Ctx::kUseUmma && N_WARPS > 4;
    static constexpr bool kHasStageBS = Ctx::kWeightScaleGroupSize > 0 && (Ctx::kIsGroupWeightScale || Ctx::kIsBlockWeightScale);
    static constexpr bool kUsesPlainStageLayout = kHasStageBS && !kHasDynamicWarpGroup && !kUseMxmma && !Ctx::kUseWgmmaSsNLayout &&
                                                  !(Ctx::kUsePackedKLayout && kUseFusedE8m0Scale) && !kIsBlock && !Ctx::kUseMmaGroupScaleLayout1;
    static constexpr bool kUseCachedLayout2 = kUsesPlainStageLayout && !kUseFusedE8m0Scale && !kIsChannel && !kUseWgmma && ElementA::kBits != 16;
    static constexpr bool kUseCachedLayout1 = kUsesPlainStageLayout && !kUseCachedLayout2;

    Ctx &ctx;
    uint32_t stage0_bs_addr = 0;

   public:
    CUDA_INLINE S2RMemoryLoaderBS(Ctx &ctx) : ctx(ctx) {
        if constexpr (kUseCachedLayout1) {
            uint32_t base_addr = ctx.smem_stage_bs_addr(0);
            using LoadType = typename LoadTypeChooser<WarpShape::N / 8 * ElementBS::kBits / 8>::Type;
            constexpr uint32_t kNumWarpsPerPackBlock = 64 / WarpShape::N;
            constexpr uint32_t kPackBlockSize = 64 * ElementBS::kBits / 8 / sizeof(LoadType);
            uint32_t lane_id = ctx.lane_id();
            uint32_t n_warp_id = ctx.n_warp_id();
            uint32_t pack_block_id = n_warp_id / kNumWarpsPerPackBlock;
            uint32_t s_sh_rd = (lane_id / 4) * kNumWarpsPerPackBlock + n_warp_id % kNumWarpsPerPackBlock + pack_block_id * kPackBlockSize;
            stage0_bs_addr = base_addr + s_sh_rd * sizeof(LoadType);
        } else if constexpr (kUseCachedLayout2) {
            uint32_t base_addr = ctx.smem_stage_bs_addr(0);
            using LoadType = typename LoadTypeChooser<MIN(WarpShape::N, 32) / 4 * ElementBS::kBits / 8>::Type;
            constexpr uint32_t kNumWarpsPerPackBlock = 32 / MIN(WarpShape::N, 32);
            constexpr uint32_t kPackBlockSize = 32 * ElementBS::kBits / 8 / sizeof(LoadType);
            uint32_t lane_id = ctx.lane_id();
            uint32_t n_warp_id = ctx.n_warp_id();
            uint32_t pack_block_id = n_warp_id / kNumWarpsPerPackBlock;
            uint32_t s_sh_rd = (lane_id % 4) * kNumWarpsPerPackBlock + n_warp_id % kNumWarpsPerPackBlock +
                               pack_block_id * kPackBlockSize * CEIL_DIV(WarpShape::N, 32);
            stage0_bs_addr = base_addr + s_sh_rd * sizeof(LoadType);
        }
    }

    CUDA_INLINE
    void load_sf(uint32_t stage_id, uint32_t *regs_ptr, int32_t iter_id) {
        const uint32_t stage_addr = ctx.smem_stage_bs_addr(stage_id);
        uint32_t warp_id = ctx.warp_id();
        uint32_t lane_id = threadIdx.x % 32;

        uint32_t k_warp_base = (warp_id / (M_WARPS * N_WARPS)) * WarpShape::K + iter_id * kPartMmaShapeK;
        uint32_t group_base = k_warp_base / kGroupSize / (kScaleVec == 1 ? 2 : 4);

        if constexpr (kScaleVec == 1 && WarpShape::N == 16) {
            uint32_t s_sh_rd = lane_id / 4;
            uint32_t idx = group_base * (BlockShape::N / 2) + (warp_id % N_WARPS) * (WarpShape::N / 2) + s_sh_rd;
            regs_ptr[0] = ld_shared_val<uint32_t>(stage_addr + idx * sizeof(uint32_t));
        } else if constexpr (WarpShape::N == 32 && kScaleVec == 1) {
            uint32_t s_sh_rd = (lane_id % 2) * 8 + lane_id / 4;
            uint32_t idx = group_base * (BlockShape::N / 2) + (warp_id % N_WARPS) * (WarpShape::N / 2) + s_sh_rd;
            regs_ptr[0] = ld_shared_val<uint32_t>(stage_addr + idx * sizeof(uint32_t));
        } else if constexpr (WarpShape::N == 16) {
            uint32_t n_warp_id = warp_id % N_WARPS;
            uint32_t s_sh_rd = ((lane_id % 4) ^ ((n_warp_id % 2) * 2)) * 8 + lane_id / 4;
            uint32_t n_warp_group_base = n_warp_id / 2 * 32;
            uint32_t idx = group_base * BlockShape::N + n_warp_group_base + s_sh_rd;
            regs_ptr[0] = ld_shared_val<uint32_t>(stage_addr + idx * sizeof(uint32_t));
        } else {
            uint32_t s_sh_rd = lane_id % 4 * 8 + lane_id / 4;
            constexpr uint32_t kRowStride = kScaleVec == 1 ? BlockShape::N / 2 : BlockShape::N;
            uint32_t nb = (warp_id % N_WARPS) * (kScaleVec == 1 ? WarpShape::N / 2 : WarpShape::N);
            uint32_t base_addr = stage_addr + (group_base * kRowStride + nb + s_sh_rd) * sizeof(uint32_t);

            PRAGMA_UNROLL
            for (uint32_t i = 0; i < WarpShape::N / (kScaleVec == 1 ? 64 : 32); i++) {
                regs_ptr[i] = ld_shared_val<uint32_t>(base_addr + i * 32 * sizeof(uint32_t));
            }
        }
    }

    CUDA_INLINE
    void load(uint32_t stage_id, uint32_t *regs_ptr, int32_t iter_id) {
        if constexpr (kUseCachedLayout1) {
            using LoadType = typename LoadTypeChooser<WarpShape::N / 8 * ElementBS::kBits / 8>::Type;
            uint32_t group_byte_offset = 0;
            if constexpr (kGroupSize < BlockShape::K) {
                uint32_t k_index = ctx.k_warp_offset() + iter_id * kPartMmaShapeK;
                group_byte_offset = (k_index / kGroupSize) * (kSmemStride * 16);
            }
            const uint32_t addr = stage0_bs_addr + stage_id * Ctx::kStageStride + group_byte_offset;
            uint32_t word = 0;
            PRAGMA_UNROLL
            for (unsigned j = 0; j < 4; ++j) {
                unsigned offset = addr - ctx.smem_stage_bs_addr(stage_id) + j;
                offset = (offset & ~63u) | ((offset & 7u) << 3) | ((offset >> 3) & 7u);
                unsigned value;
                asm volatile("ld.shared.u8 %0, [%1];" : "=r"(value) : "r"(ctx.smem_stage_bs_addr(stage_id) + offset));
                word |= value << (8 * j);
            }
            regs_ptr[0] = word;
        } else if constexpr (kUseCachedLayout2) {
            using LoadType = typename LoadTypeChooser<MIN(WarpShape::N, 32) / 4 * ElementBS::kBits / 8>::Type;
            constexpr uint32_t kPackBlockSize = 32 * ElementBS::kBits / 8 / sizeof(LoadType);
            uint32_t group_byte_offset = 0;
            if constexpr (kGroupSize < BlockShape::K) {
                uint32_t k_index = ctx.k_warp_offset() + iter_id * kPartMmaShapeK;
                group_byte_offset = (k_index / kGroupSize) * (kSmemStride * 16);
            }
            const uint32_t addr = stage0_bs_addr + stage_id * Ctx::kStageStride + group_byte_offset;
            LoadType *dst = reinterpret_cast<LoadType *>(regs_ptr);
            PRAGMA_UNROLL
            for (uint32_t j = 0; j < CEIL_DIV(WarpShape::N, 32); j++) {
                dst[j] = ld_shared_val<LoadType>(addr + kPackBlockSize * j * sizeof(LoadType));
            }
        } else {
            load_at(ctx.smem_stage_bs_addr(stage_id), regs_ptr, iter_id);
        }
    }

    CUDA_INLINE
    void load_channel(uint32_t *regs_ptr) {
        if constexpr (kIsChannel) {
            load_at(ctx.smem_channel_bs_addr(), regs_ptr, -1);
        }
    }

    CUDA_INLINE
    void load_at(uint32_t smem_addr, uint32_t *regs_ptr, int32_t iter_id) {
        if constexpr (Ctx::kUseWgmmaSsNLayout && !kIsBlock) {
            load_wgmma_ss(smem_addr, regs_ptr, iter_id);
        } else if constexpr (Ctx::kUsePackedKLayout && kUseFusedE8m0Scale) {
            load_packed_k(smem_addr, regs_ptr, iter_id);
        } else if constexpr (kIsBlock) {
            load_block(smem_addr, regs_ptr, iter_id);
        } else if constexpr (Ctx::kUseMmaGroupScaleLayout1) {
            load_mma_layout1(smem_addr, regs_ptr, iter_id);
        } else if constexpr (!kUseFusedE8m0Scale && (kIsChannel || (!kUseWgmma && ElementA::kBits != 16))) {
            load_layout2(smem_addr, regs_ptr, iter_id);
        } else {
            load_layout1(smem_addr, regs_ptr, iter_id);
        }
    }

    CUDA_INLINE
    void load_wgmma_ss(uint32_t smem_addr, uint32_t *regs_ptr, int32_t iter_id) {
        constexpr uint32_t kScalesPerFragment = kIsChannel ? 4 : 2;
        using LoadType = typename LoadTypeChooser<kScalesPerFragment * ElementBS::kBits / 8>::Type;
        LoadType *destination = reinterpret_cast<LoadType *>(regs_ptr);
        PRAGMA_UNROLL
        for (uint32_t j = 0; j < WarpShape::N / 16; ++j) {
            uint32_t tile = ctx.wgmma_ss_n_tile(j);
            uint32_t offset;
            if constexpr (kIsChannel)
                offset = tile / 2 * 8 + ctx.lane_id() / 8 * 2 + tile % 2;
            else
                offset = tile / 4 * 32 + ctx.lane_id() / 4 * 4 + tile % 4;
            if constexpr (!kIsChannel && kGroupSize < BlockShape::K)
                offset += (ctx.k_warp_offset() + iter_id * kPartMmaShapeK) / kGroupSize * BlockShape::N / kScalesPerFragment;
            destination[j] = ld_shared_val<LoadType>(smem_addr + offset * sizeof(LoadType));
        }
    }

    CUDA_INLINE
    void load_packed_k(uint32_t smem_addr, uint32_t *regs_ptr, uint32_t iter_id) {
        static_assert(kUseWgmma && ElementBS::kBits == 8);
        static_assert(kGroupSize >= kPartMmaShapeK);
        static_assert(WarpShape::K % (2 * kPartMmaShapeK) == 0);
        constexpr uint32_t kNumKSlabs = WarpShape::K / kPartMmaShapeK;
        const uint32_t n_tile = ctx.n_warp_offset() / 16 + iter_id;
        // Layout1 packs the two N8 scale rows used by an N16 RS fragment.
        const uint32_t n_index = ctx.lane_id() / 4 * 4 + n_tile % 4 + n_tile / 4 * 32;
        PRAGMA_UNROLL
        for (uint32_t slab = 0; slab < kNumKSlabs; slab += 2) {
            const uint32_t k_base = ctx.k_warp_offset() + slab * kPartMmaShapeK;
            const uint32_t group0 = k_base / kGroupSize;
            const uint32_t group1 = (k_base + kPartMmaShapeK) / kGroupSize;
            uint16_t s0 = ld_shared_val<uint16_t>(smem_addr + (group0 * BlockShape::N / 2 + n_index) * sizeof(uint16_t));
            uint16_t s1 = ld_shared_val<uint16_t>(smem_addr + (group1 * BlockShape::N / 2 + n_index) * sizeof(uint16_t));
            regs_ptr[slab / 2] = uint32_t(s0) | (uint32_t(s1) << 16);
        }
    }

    CUDA_INLINE
    void load_block(uint32_t smem_addr, uint32_t *regs_ptr, int32_t iter_id) {
        static_assert(kGroupSizeN >= 64);

        if constexpr (Ctx::kUseWgmmaSsNLayout) {
            uint32_t group = (ctx.k_warp_offset() + iter_id * kPartMmaShapeK) / kGroupSize;
            PRAGMA_UNROLL
            for (uint32_t j = 0; j < WarpShape::N / 16; ++j) {
                uint32_t idx = group * CEIL_DIV(BlockShape::N, kGroupSizeN) + ctx.wgmma_ss_n_tile(j) * 16 / kGroupSizeN;
                regs_ptr[j] = ld_shared_val<uint32_t>(smem_addr + idx * sizeof(uint32_t));
            }
            return;
        }
        uint32_t index = ctx.n_warp_offset() / kGroupSizeN;
        if constexpr (BlockShape::K >= kGroupSize) {
            uint32_t k_index = ctx.k_warp_offset() + iter_id * kPartMmaShapeK;
            uint32_t group_index = k_index / kGroupSize;
            index += group_index * CEIL_DIV(BlockShape::N, kGroupSizeN);
        }
        regs_ptr[0] = ld_shared_val<uint32_t>(smem_addr + index * sizeof(uint32_t));
    };

    CUDA_INLINE
    void load_mma_layout1(uint32_t smem_addr, uint32_t *regs_ptr, int32_t iter_id) {
        static_assert(BlockShape::N >= 64);
        constexpr uint32_t kScalesPerParity = WarpShape::N / 8;
        constexpr uint32_t kBytesPerParity = kScalesPerParity * ElementBS::kBits / 8;
        using LoadType = typename LoadTypeChooser<kBytesPerParity>::Type;
        constexpr uint32_t kLoadsPerParity = kBytesPerParity / sizeof(LoadType);

        uint32_t n_base = ctx.n_warp_offset();
        uint32_t offset = n_base / 64 * 64 + ctx.lane_id() % 4 * 16 + n_base % 64 / 8;
        if constexpr (kGroupSize < BlockShape::K) {
            uint32_t k_index = ctx.k_warp_offset() + iter_id * kPartMmaShapeK;
            offset += k_index / kGroupSize * BlockShape::N;
        }
        LoadType *destination = reinterpret_cast<LoadType *>(regs_ptr);

        // Keep even and odd N channels in separate register sequences. Conversion
        // preserves this order; accumulator updates select the corresponding scale.
        PRAGMA_UNROLL
        for (uint32_t parity = 0; parity < 2; ++parity) {
            const uint32_t parity_addr = smem_addr + (offset + parity * 8) * ElementBS::kBits / 8;
            PRAGMA_UNROLL
            for (uint32_t i = 0; i < kLoadsPerParity; ++i) {
                destination[parity * kLoadsPerParity + i] = ld_shared_val<LoadType>(parity_addr + i * sizeof(LoadType));
            }
        }
    }

    CUDA_INLINE
    void load_layout1(uint32_t smem_addr, uint32_t *regs_ptr, int32_t iter_id) {
        static_assert(BlockShape::N >= 64);
        uint32_t lane_id = ctx.lane_id();
        uint32_t n_warp_id = ctx.n_warp_id();

        using LoadType = typename LoadTypeChooser<WarpShape::N / 8 * ElementBS::kBits / 8>::Type;
        constexpr uint32_t kNumWarpsPerPackBlock = 64 / WarpShape::N;
        constexpr uint32_t kPackBlockSize = 64 * ElementBS::kBits / 8 / sizeof(LoadType);
        uint32_t pack_block_id = n_warp_id / kNumWarpsPerPackBlock;

        uint32_t s_sh_rd = (lane_id / 4) * kNumWarpsPerPackBlock + n_warp_id % kNumWarpsPerPackBlock + pack_block_id * kPackBlockSize;

        if constexpr (kGroupSize < BlockShape::K) {
            uint32_t k_index = ctx.k_warp_offset() + iter_id * kPartMmaShapeK;
            uint32_t group_index = k_index / kGroupSize;
            s_sh_rd += group_index * (kSmemStride * 16 / sizeof(LoadType));
        };

        reinterpret_cast<LoadType *>(regs_ptr)[0] = ld_shared_val<LoadType>(smem_addr + s_sh_rd * sizeof(LoadType));
    }

    CUDA_INLINE
    void load_layout2(uint32_t smem_addr, uint32_t *regs_ptr, int32_t iter_id) {
        uint32_t lane_id = ctx.lane_id();
        uint32_t n_warp_id = ctx.n_warp_id();

        using LoadType = typename LoadTypeChooser<MIN(WarpShape::N, 32) / 4 * ElementBS::kBits / 8>::Type;
        constexpr uint32_t kNumWarpsPerPackBlock = 32 / MIN(WarpShape::N, 32);
        constexpr uint32_t kPackBlockSize = 32 * ElementBS::kBits / 8 / sizeof(LoadType);

        uint32_t pack_block_id = n_warp_id / kNumWarpsPerPackBlock;
        uint32_t s_sh_rd = (kIsChannel && kUseWgmma) ? (lane_id / 8) : (lane_id % 4);
        s_sh_rd = s_sh_rd * kNumWarpsPerPackBlock + n_warp_id % kNumWarpsPerPackBlock + pack_block_id * kPackBlockSize * CEIL_DIV(WarpShape::N, 32);

        if constexpr (kGroupSize < BlockShape::K) {
            uint32_t k_index = ctx.k_warp_offset() + iter_id * kPartMmaShapeK;
            uint32_t group_index = k_index / kGroupSize;
            s_sh_rd += group_index * (kSmemStride * 16 / sizeof(LoadType));
        };

        const uint32_t base_addr = smem_addr + s_sh_rd * sizeof(LoadType);
        LoadType *reg_ptr_load = reinterpret_cast<LoadType *>(regs_ptr);

        PRAGMA_UNROLL
        for (uint32_t j = 0; j < CEIL_DIV(WarpShape::N, 32); j++) {
            reg_ptr_load[j] = ld_shared_val<LoadType>(base_addr + kPackBlockSize * j * sizeof(LoadType));
        }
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
    if (i % 4 == 0) scales[group * N + n] = e;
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
