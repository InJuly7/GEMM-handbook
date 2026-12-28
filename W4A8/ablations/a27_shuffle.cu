// SPDX-License-Identifier: Apache-2.0
// a27_shuffle | s20_lop | 跨 lane 转置用共享暂存代替 shuffle
// Humming 2c3631b, SM90a, CUDA 12.8.
// export H=third-party/humming/humming/include
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a --expt-relaxed-constexpr -I$H -o b W4A8/ablations/a27_shuffle.cu -lcublas -lcuda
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
#define EpilogueSmemWriter DefaultEpilogueSmemWriter
#include <humming/epilogue/smem_writer.cuh>
#undef EpilogueSmemWriter
// Inlined from humming/epilogue/smem_writer.cuh
template <class Ctx, class MMA, class ArithClass>
class EpilogueSmemWriter : F16Conversion<typename Ctx::ElementC> {
   private:
    using SharedStorage = typename Ctx::SharedStorage;
    using MmaOpClass = typename Ctx::MmaOpClass;
    using BlockShape = typename Ctx::BlockShape;
    using WarpShape = typename Ctx::WarpShape;
    using ElementA = typename Ctx::ElementA;
    using ElementC = typename Ctx::ElementC;

    static constexpr bool kUseWgmma = Ctx::kUseWgmma;

    using scalar_t = typename F16Conversion<ElementC>::scalar_t;
    using scalar_t2 = typename F16Conversion<ElementC>::scalar_t2;
    using MmaShape = typename MmaOpClass::MmaShape;
    using ValTypeC = typename MmaOpClass::ValTypeC;
    using CRegistersArrayType = typename MMA::CRegistersArrayType;

    static constexpr uint32_t kOutputRows = SharedStorage::kOutputRows;
    static constexpr uint32_t kNumMathThreads = Ctx::kNumMathThreads;
    static constexpr bool kHasInputScale = ElementA::kBits != 16;
    static constexpr bool kIsGroupInputScale = kHasInputScale && Ctx::kInputScaleGroupSize > 0;
    static constexpr bool kIsGroupWeightScale = Ctx::kIsGroupWeightScale;
    static constexpr bool kIsBlockWeightScale = Ctx::kIsBlockWeightScale;
    static constexpr bool kUseIntWeightScale = Ctx::kUseIntWeightScale;
    static constexpr bool kUseFusedE8m0Scale = Ctx::kUseFusedE8m0Scale;
    static constexpr bool kHasGroupScale = kIsGroupInputScale || kIsGroupWeightScale || kIsBlockWeightScale;
    static constexpr bool kIsIntAccum =
        std::is_same<ValTypeC, int32_t>::value && (!kHasGroupScale || kUseIntWeightScale || (kUseFusedE8m0Scale && !kIsGroupInputScale));

    static constexpr uint32_t M_WARPS = BlockShape::M / WarpShape::M;
    static constexpr uint32_t N_WARPS = BlockShape::N / WarpShape::N;
    static constexpr uint32_t K_WARPS = BlockShape::K / WarpShape::K;
    static_assert(BlockShape::N >= 64);

   public:
    Ctx &ctx;
    ArithClass &arith;

    CUDA_INLINE
    EpilogueSmemWriter(Ctx &ctx, ArithClass &arith) : ctx(ctx), arith(arith) {}

    CUDA_INLINE
    void write(uint32_t *regs_ptr, uint32_t slice_count, uint32_t first_row) {
        if (ctx.k_warp_id() != 0) return;

        auto &regs = *reinterpret_cast<CRegistersArrayType *>(regs_ptr);
        scalar_t2 *smem_half2_ptr = reinterpret_cast<scalar_t2 *>(ctx.smem.reduce.data);
        uint32_t smem = offsetof(SharedStorage, reduce.data) / 128 % 8;
        using PackTypeC = std::conditional_t<sizeof(ValTypeC) == 2, scalar_t2, std::conditional_t<kIsIntAccum, int2, float2>>;

        uint32_t laneid = ctx.lane_id();
        uint32_t warpid = ctx.warp_id();
        uint32_t warp_delta_row = ctx.m_warp_offset();
        uint32_t n_warp_id = ctx.n_warp_id();
        uint32_t group_warp_id = warpid % 4;
        auto write_to_smem = [&](PackTypeC val, uint32_t row_8x8block, uint32_t col_8x8block) {
            scalar_t2 val_half2;

            if constexpr (Ctx::kOutputChunkRows) {
                uint32_t output_row = warp_delta_row + 8 * (kUseWgmma ? col_8x8block : row_8x8block);
                if (output_row < first_row || output_row >= first_row + kOutputRows) return;
            }

            if constexpr (kUseWgmma) {
                // Preserve the 1024-byte TMA swizzle period before dynamic shared storage.
                __shared__ volatile unsigned tmp[512];
                unsigned t = threadIdx.x;
                bool odd = (t / 4) % 2;
                tmp[t] = __float_as_uint(odd ? val.x : val.y);
                __syncwarp();
                float exchanged = __uint_as_float(tmp[t ^ 4]);
                __syncwarp();
                if (odd)
                    val.x = exchanged;
                else
                    val.y = exchanged;
            }
            if constexpr (USE_PPU && sizeof(ValTypeC) == 2) {
                // PPU use_f16_accum requires an additional accumulator layout conversion.
                uint32_t &bits = *reinterpret_cast<uint32_t *>(&val);
                uint32_t source_lane = (laneid >> 1) & 1u;
                uint32_t even = __shfl_sync(0xffffffff, bits, source_lane, 4);
                uint32_t odd = __shfl_sync(0xffffffff, bits, source_lane + 2, 4);
                bits = __byte_perm(even, odd, (laneid & 1u) ? 0x7632 : 0x5410);
            }
            if constexpr (sizeof(ValTypeC) != 4) {
                val_half2 = val;
            } else if constexpr (kIsIntAccum) {
                float2 val_float2 = {__int2float_rn(val.x), __int2float_rn(val.y)};
                if constexpr (kUseWgmma) {
                    arith.may_apply_f32_on_smem_write(val_float2, col_8x8block, row_8x8block);
                } else {
                    arith.may_apply_f32_on_smem_write(val_float2, row_8x8block, col_8x8block);
                }
                val_half2 = this->float22num2(val_float2);
            } else {
                if constexpr (kUseWgmma) {
                    arith.may_apply_f32_on_smem_write(val, col_8x8block, row_8x8block);
                } else {
                    arith.may_apply_f32_on_smem_write(val, row_8x8block, col_8x8block);
                }
                val_half2 = this->float22num2(val);
            };

            uint32_t &val_uint = *reinterpret_cast<uint32_t *>(&val_half2);
            if constexpr (kUseWgmma) {
                arith.may_apply_on_smem_write(val_uint, col_8x8block, row_8x8block);
            } else {
                arith.may_apply_on_smem_write(val_uint, row_8x8block, col_8x8block);
            }

            if constexpr (!kUseWgmma) {
                uint32_t sub_row = laneid / 4;
                uint32_t row = warp_delta_row + 8 * row_8x8block + sub_row - first_row;
                uint32_t col = col_8x8block * 4 + WarpShape::N / 2 * n_warp_id;

                row = row + kOutputRows * (col / 32);
                col = ((col % 32 / 4) ^ ((sub_row + smem) % 8)) * 4 + laneid % 4;

                uint32_t idx = row * 32 + col;
                smem_half2_ptr[idx] = val_half2;
            } else {
                uint32_t sub_row = (laneid % 4) * 2 + (laneid % 8) / 4;
                uint32_t row = warp_delta_row + 8 * col_8x8block + sub_row - first_row;

                uint32_t output_warp = n_warp_id;
                if constexpr (Ctx::kUseWgmmaSsNLayout) {
                    output_warp = ctx.wgmma_ss_n_tile(row_8x8block / 2);
                    row_8x8block %= 2;
                }
                constexpr uint32_t count = Ctx::kUseWgmmaSsNLayout ? 4 : (64 / WarpShape::N);
                uint32_t col1 = ((output_warp % count * (8 / count) + row_8x8block) ^ ((sub_row + smem) % 8)) * 4 + laneid / 8;
                uint32_t col2 = (output_warp / count) * (kOutputRows * 64 / 2);
                uint32_t idx = row * 32 + col1 + col2;
                smem_half2_ptr[idx] = val_half2;
            }
        };

        PRAGMA_UNROLL
        for (uint32_t i = 0; i < sizeof(regs) / sizeof(regs[0]); i++) {
            PRAGMA_UNROLL
            for (uint32_t j = 0; j < sizeof(regs[0]) / sizeof(regs[0][0]); j++) {
                auto part_regs = reinterpret_cast<PackTypeC *>(&regs[i][j]);
                constexpr uint32_t inner_m = (kUseWgmma ? (MmaShape::N / 4) : MmaShape::M) / 8;
                constexpr uint32_t inner_n = sizeof(regs[0][0]) / sizeof(PackTypeC) / inner_m;

                PRAGMA_UNROLL
                for (uint32_t m = 0; m < inner_m; m++) {
                    PRAGMA_UNROLL
                    for (uint32_t n = 0; n < inner_n; n++) {
                        uint32_t row_index = i * inner_m + (USE_PPU ? n : m);
                        uint32_t col_index = j * inner_n + (USE_PPU ? m : n);
                        write_to_smem(part_regs[n * inner_m + m], row_index, col_index);
                    }
                }
            }
        }
    }

    template <class WriteChunk>
    CUDA_INLINE void write_umma(MMA &mma, uint32_t slice_id, uint32_t slice_count, WriteChunk write_chunk) {
        // Overlapped accumulators can emit other rows before row zero. Prepare
        // channel scales before either output order reads them.
        arith.may_process_on_smem_write(0, 0);
        // Specialize both output orders so scale-array indices stay compile-time constants.
        if constexpr (MMA::kAccumulatorStride != 0 && MMA::kAccumulatorStride < WarpShape::M) {
            if (mma.output_chunk_index(0) != 0)
                write_umma_order<true>(mma, slice_id, slice_count, write_chunk);
            else
                write_umma_order<false>(mma, slice_id, slice_count, write_chunk);
        } else
            write_umma_order<false>(mma, slice_id, slice_count, write_chunk);
    }

    template <bool kRotate, class WriteChunk>
    CUDA_INLINE void write_umma_order(MMA &mma, uint32_t slice_id, uint32_t slice_count, WriteChunk write_chunk) {
        constexpr bool kChunked = Ctx::kOutputChunkRows != 0;
        constexpr uint32_t kStorageRows = kOutputRows;
        uint32_t lane = ctx.lane_id();
        uint32_t warp = ctx.math_thread_id() / 32;
        uint32_t n_partition = ctx.math_group;
        uint32_t column = n_partition * 128 + warp * 32 + (lane / 8) * 8;
        uint32_t row_in_matrix = Ctx::kUmmaCtaGroupSize == 2 ? lane % 8 : (lane % 8) / 2 + (lane % 2) * 4;
        uint32_t smem_base = offsetof(SharedStorage, reduce.data) / 128 % 8;
        uint32_t output_base = cast_smem_ptr_to_uint(ctx.smem.reduce.data);
        uint32_t chunk_step = 0;

        PRAGMA_UNROLL
        for (uint32_t step = 0; step < CEIL_DIV(WarpShape::M, 32); step++) {
            uint32_t m = kRotate ? (step + MMA::kAccumulatorStride / 32) % CEIL_DIV(WarpShape::M, 32) : step;
            uint32_t lower[16];
            uint32_t upper[16];
            uint32_t rows = MIN(32, WarpShape::M - m * 32);
            mma.load_output_chunk(m, rows, lower, upper);
            if constexpr (kChunked && (!Ctx::kIsIndexedGemm || MMA::kCanOverlapAccumulators)) {
                if (step + 1 == MMA::kAccumulatorReleaseChunks && ctx.math_group + 1 == MMA::kOutputGroups) {
                    tcgen05_fence_before_thread_sync();
                    ctx.sync_math_threads();
                    if (ctx.math_thread_id() == 0) {
                        if constexpr (Ctx::kUmmaCtaGroupSize == 2)
                            mbarrier_arrive<true>(__cluster_map_shared_rank(&ctx.smem.umma_accumulator_free, 0));
                        else
                            mbarrier_arrive(&ctx.smem.umma_accumulator_free);
                    }
                }
            }
            PRAGMA_UNROLL
            for (uint32_t group = 0; group < rows / 8; group++) {
                uint32_t first_row = m * 32 + group * 8;
                uint32_t local_row = kChunked ? first_row % kStorageRows : first_row;
                uint32_t buffer_offset = 0;
                if constexpr (kChunked) {
                    buffer_offset = ((chunk_step + output_chunk_phase) % 2) * kStorageRows * BlockShape::N;
                    if (local_row == 0) {
                        if constexpr (Ctx::kUseTmaC) tma_wait_store_group<1, true>();
                        ctx.sync_math_threads();
                    }
                }
                uint32_t values[4];
                // TMEM holds N in rows and M in columns. stmatrix writes four 8-column
                // matrices from the two 16-row TMEM loads.
                if constexpr (Ctx::kUmmaCtaGroupSize == 2) {
                    values[0] = convert_umma_pair(lower[group * 4], lower[group * 4 + 1], m * 4 + group, 0);
                    values[1] = convert_umma_pair(lower[group * 4 + 2], lower[group * 4 + 3], m * 4 + group, 1);
                    values[2] = convert_umma_pair(upper[group * 4], upper[group * 4 + 1], m * 4 + group, 2);
                    values[3] = convert_umma_pair(upper[group * 4 + 2], upper[group * 4 + 3], m * 4 + group, 3);
                } else {
                    values[0] = convert_umma_pair(lower[group * 4], lower[group * 4 + 2], m * 4 + group, 0);
                    values[1] = convert_umma_pair(lower[group * 4 + 1], lower[group * 4 + 3], m * 4 + group, 1);
                    values[2] = convert_umma_pair(upper[group * 4], upper[group * 4 + 2], m * 4 + group, 2);
                    values[3] = convert_umma_pair(upper[group * 4 + 1], upper[group * 4 + 3], m * 4 + group, 3);
                }
                uint32_t row = local_row + row_in_matrix;
                uint32_t swizzled_column = ((column % 64 / 8) ^ ((row + smem_base) % 8)) * 8;
                uint32_t output_offset = buffer_offset + (row + kStorageRows * (column / 64)) * 64 + swizzled_column;
                st_shared<4, true>(output_base + output_offset * 2, values);
                if constexpr (kChunked) {
                    if (local_row + 8 == kStorageRows || first_row + 8 == WarpShape::M) {
                        uint32_t chunk_first_row = first_row - local_row;
                        uint32_t chunk_rows = local_row + 8;
                        if constexpr (ArithClass::kNeedsPackedOutputTransform)
                            apply_umma_packed_output_arithmetic(chunk_first_row, chunk_rows, buffer_offset / 8, kStorageRows);
                        if constexpr (Ctx::kUseTmaC) tma_fence_async_shared();
                        ctx.sync_math_threads();
                        write_chunk(chunk_first_row, chunk_rows, buffer_offset / 8);
                        if constexpr (!Ctx::kUseTmaC) ctx.sync_math_threads();
                        chunk_step++;
                    }
                }
            }
        }
        // Publish all partial sums before another slice acquires the output lock.
        if constexpr (kChunked && Ctx::kUseTmaC && Ctx::kUseStreamK) {
            if (slice_count > 1 && slice_id != slice_count - 1) tma_wait_store_group<0>();
        }
        if constexpr (kChunked)
            output_chunk_phase ^= CEIL_DIV(WarpShape::M, kStorageRows) % 2;
        else if constexpr (ArithClass::kNeedsPackedOutputTransform) {
            apply_umma_packed_output_arithmetic();
        }
    }

   private:
    uint32_t output_chunk_phase = 0;

    CUDA_INLINE uint32_t convert_umma_pair(uint32_t first, uint32_t second, uint32_t row_group, uint32_t column_group) {
        float first_value = __uint_as_float(first);
        float second_value = __uint_as_float(second);
        if constexpr (kIsIntAccum) {
            first_value = float(int32_t(first));
            second_value = float(int32_t(second));
        }
        arith.apply_native_f32_output_scale(first_value, second_value, row_group, column_group);
        float2 values = {first_value, second_value};
        auto packed = this->float22num2(values);
        return *reinterpret_cast<uint32_t *>(&packed);
    }

    CUDA_INLINE void apply_umma_packed_output_arithmetic(uint32_t first_row = 0,
                                                         uint32_t rows = WarpShape::M,
                                                         uint32_t buffer_offset = 0,
                                                         uint32_t storage_rows = BlockShape::M) {
        uint32_t n_partition = ctx.math_group;
        uint32_t warp = ctx.math_thread_id() / 32;
        uint32_t lane = ctx.lane_id();
        uint32_t smem_base = offsetof(SharedStorage, reduce.data) / 128 % 8;

        __syncwarp();
        for (uint32_t row = lane / 4; row < rows; row += 8) {
            PRAGMA_UNROLL
            for (uint32_t pair = 0; pair < 4; pair++) {
                // Visit stmatrix's transposed groups in the channel loader's register order.
                uint32_t column = n_partition * 128 + warp * 32 + pair * 8;
                uint32_t swizzled_chunk = (column % 64 / 8) ^ ((row + smem_base) % 8);
                uint32_t offset = buffer_offset + (row + storage_rows * (column / 64)) * 8 + swizzled_chunk;
                uint32_t *pairs = reinterpret_cast<uint32_t *>(&ctx.smem.reduce.data[offset]);
                uint32_t value = pairs[lane % 4];
                arith.may_apply_on_smem_write(value, (first_row + row) / 8, pair);
                pairs[lane % 4] = value;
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
