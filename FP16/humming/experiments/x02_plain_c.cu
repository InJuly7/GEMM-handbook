// SPDX-License-Identifier: GPL-3.0-only
// x02_plain_c | h12_stream | smem-swizzle | 消融 C 的 128 B swizzle，写入坐标和 TMA 描述符同时调整
// Humming 2c3631b (Apache-2.0), extracted dense specialization. Driver adapted from SM80 (GPL-3.0).
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a --expt-relaxed-constexpr -Ithird-party/humming/humming/include FP16/humming/experiments/x02_plain_c.cu
// -lcublas -lcuda -o bench && ./bench
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <cublas_v2.h>
#include <initializer_list>
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#define HUMMING_DEBUG_KERNEL 0
constexpr int BM = 64, BN = 256, WN = 64, Grid = 156;
#include <humming/utils/all.cuh>
#include <humming/arith/epilogue_arith.cuh>
#include <humming/epilogue/smem_writer.cuh>
template <class Ctx, class MMA, class ArithClass>
class Alternative : F16Conversion<typename Ctx::ElementC> {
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
    Alternative(Ctx &ctx, ArithClass &arith) : ctx(ctx), arith(arith) {}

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

            if constexpr (kUseWgmma) shlf_trans_mma_c(val);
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
                col = ((col % 32 / 4)) * 4 + laneid % 4;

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
                uint32_t col1 = ((output_warp % count * (8 / count) + row_8x8block)) * 4 + laneid / 8;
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
};
#define EpilogueSmemWriter Alternative
#include <humming/kernel/common.cuh>
#undef EpilogueSmemWriter

#define HUMMING_SM_VERSION 90
#define HUMMING_SHAPE_N 8192
#define HUMMING_SHAPE_K 8192
#define HUMMING_PAD_SHAPE_N 0
#define HUMMING_PAD_SHAPE_K 0
#define HUMMING_NUM_EXPERTS 0
#define HUMMING_INPUT_SCALE_GROUP_SIZE 0
#define HUMMING_WEIGHT_SCALE_GROUP_SIZE 0
#define HUMMING_WEIGHT_SCALE_GROUP_SIZE_N 0
#define HUMMING_USE_INT_WEIGHT_SCALE 0
#define HUMMING_USE_FUSED_E8M0_SCALE 0
#define HUMMING_HAS_ZERO_POINT 0
#define HUMMING_IS_FP_ZERO_POINT 0
#define HUMMING_HAS_BIAS 0
#define HUMMING_USE_PACKED_K_LAYOUT 0
#define HUMMING_IS_CHANNEL_WEIGHT_SCALE 1
#define HUMMING_IS_BLOCK_WEIGHT_SCALE 0
#define HUMMING_IS_GROUP_WEIGHT_SCALE 0
#define HUMMING_IS_TENSOR_WEIGHT_SCALE 0
#define HUMMING_IS_CHANNEL_WEIGHT_SCALE_2 0
#define HUMMING_IS_TENSOR_WEIGHT_SCALE_2 0
#define HUMMING_HAS_CHANNEL_WEIGHT_SCALE 1
#define HUMMING_HAS_TENSOR_WEIGHT_SCALE 0
#define HUMMING_HAS_INPUT_SCALE 0
#define HUMMING_HAS_INPUT_SCALE_2 0
#define HUMMING_IS_GROUP_INPUT_SCALE 0
#define HUMMING_IS_TOKEN_INPUT_SCALE 0
#define HUMMING_IS_TENSOR_INPUT_SCALE 0
#define HUMMING_IS_TOKEN_INPUT_SCALE_2 0
#define HUMMING_IS_TENSOR_INPUT_SCALE_2 0
#define HUMMING_USE_RAW_WEIGHT 0
#define HUMMING_USE_FLAT_WEIGHT 1
#define HUMMING_USE_LDMATRIX_DEQUANT 0
#define HUMMING_USE_NATIVE_DEQUANT 0
#define HUMMING_USE_BLOCK_SCALED_MMA 0
#define HUMMING_MMA_SCALE_GROUP_SIZE 32
#define HUMMING_WEIGHT_SHAPE_N 8192
#define HUMMING_WEIGHT_SHAPE_K 8192

#define HUMMING_USE_F16_ACCUM 1
#define HUMMING_USE_BATCH_INVARIANT 0
#define HUMMING_USE_M_MAJOR_INPUT_SCALE 0
#define HUMMING_GEMM_TYPE_ID 0
#define HUMMING_IS_INDEXED_GEMM 0
#define HUMMING_IS_GROUPED_GEMM 0
#define HUMMING_IS_GROUPED_CONTIGUOUS_GEMM 0
#define HUMMING_IS_GROUPED_MASKED_GEMM 0

#define HUMMING_USE_STREAM_K 1
#define HUMMING_WGMMA_USE_LATE_AS 0
#define HUMMING_WGMMA_SPLIT_ISSUE_WAIT 0
#define HUMMING_NUM_STAGES 3
#define HUMMING_PRODUCER_STAGE_UNROLL 3
#define HUMMING_CONSUMER_STAGE_UNROLL 3
#define HUMMING_PRODUCER_REGISTERS 24
#define HUMMING_NUM_CTAS_PER_SM 2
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
#define HUMMING_RASTER_GROUP_M 36
#define HUMMING_EVICT_WEIGHTS_FIRST 0
#define HUMMING_MMA_TYPE_ID 1
#define HUMMING_USE_UMMA_SS 0
#define HUMMING_NUM_THREADS 256
#define HUMMING_NUM_MATH_THREADS 128
#define HUMMING_NUM_LOAD_THREADS 128
#define HUMMING_CONSUMER_REGISTERS 232
#define HUMMING_SMEM_REUSE_MODE_ID 2

#define HUMMING_USE_UMMA_PIPELINE 0
#define HUMMING_BLOCK_SHAPE_M 64
#define HUMMING_BLOCK_SHAPE_N 256
#define HUMMING_BLOCK_SHAPE_K 32

#include <humming/utils/storage.cuh>

template <class MmaOpClass,
          class ProblemShape,
          class BlockShape,
          class WarpShape,
          class PadShape,
          class ElementA,
          class ElementQB,
          class ElementC,
          class ElementBS,
          class LayerConfig,
          class ComputeConfig,
          class TuningConfig>
__global__ __launch_bounds__(TuningConfig::kNumThreads, TuningConfig::kNumCtasPerSm) void humming(
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaA>::Type A,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaB>::Type B,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaC>::Type C,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaAS>::Type AS,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaAS2>::Type AS2,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBS>::Type BS,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBZP>::Type BZP,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBias>::Type Bias,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBS2>::Type BS2,
    const uint32_t *sorted_ids_ptr,
    const uint32_t *expert_ids_ptr,
    const uint32_t *num_tokens_padded_ptr,
    const uint32_t *expert_layout_ptr,
    CUtensorMap *tensor_map_buffer,
    int32_t *locks,
    uint32_t shape_m,
    uint32_t top_k,
    bool use_int64_expert_layout) {
    uint64_t debug_start_clock = debug_kernel_timer_start();
    constexpr uint32_t kNumStages = TuningConfig::kNumStages;
    constexpr bool kUsePdl = TuningConfig::kUsePdl;
    constexpr auto kSmemReuseMode = TuningConfig::kSmemReuseMode;
    constexpr bool kCanOverlapEpilogue = kSmemReuseMode == SmemReuseMode::NONE || (kSmemReuseMode == SmemReuseMode::LAST_STAGE && kNumStages >= 3);

    using SharedStorage = SharedStorage<MmaOpClass, BlockShape, WarpShape, ElementA, ElementQB, ElementBS, LayerConfig, ComputeConfig, TuningConfig>;
    using Ctx = KernelContext<MmaOpClass,
                              ProblemShape,
                              BlockShape,
                              WarpShape,
                              PadShape,
                              ElementA,
                              ElementQB,
                              ElementC,
                              ElementBS,
                              LayerConfig,
                              ComputeConfig,
                              TuningConfig>;
    using Scheduler = Scheduler<Ctx>;
    using ProducerPipeline = ProducerPipeline<Ctx, kSmemReuseMode == SmemReuseMode::NONE>;
    using ConsumerPipeline = ConsumerPipeline<Ctx, ProducerPipeline::kUseContinuousRing>;
    using MainloopArithmetic = MainloopArithmetic<Ctx>;
    using EpilogueArithmetic = EpilogueArithmetic<Ctx>;
    using MMA = Mma<Ctx, MainloopArithmetic>;
    using Epilogue = EpiloguePipeline<Ctx, MMA, EpilogueArithmetic>;
    using S2RMemoryPipeline = S2RMemoryPipeline<Ctx, MMA, Epilogue>;

    extern __shared__ int4 shared_memory[];
    auto &smem = *reinterpret_cast<SharedStorage *>(shared_memory);

    const KernelParams params{shape_m,
                              top_k,
                              use_int64_expert_layout,
                              param_to_ptr(A),
                              param_to_ptr(B),
                              param_to_ptr(AS),
                              param_to_ptr(AS2),
                              param_to_ptr(BS),
                              param_to_ptr(BZP),
                              param_to_ptr(Bias),
                              param_to_ptr(C),
                              param_to_ptr(BS2),
                              sorted_ids_ptr,
                              expert_ids_ptr,
                              num_tokens_padded_ptr,
                              expert_layout_ptr,
                              tensor_map_buffer,
                              locks};
    auto ctx = Ctx(smem, params);

    if (ctx.is_load_thread()) ProducerPipeline::init_mbarrier(ctx);

    mbarrier_init_sync<((TuningConfig::kMultiCastSizeA * TuningConfig::kMultiCastSizeB) > 1)>();

    // Wait before constructing Scheduler so both producer and consumer warp groups
    // observe routing metadata written by the preceding kernel.
    constexpr bool kWaitPdlBeforeScheduler = kUsePdl && (Ctx::kIsIndexedGemm || Ctx::kIsGroupedGemm);
    if constexpr (kWaitPdlBeforeScheduler) {
        griddepcontrol_wait();
    }
    auto scheduler = Scheduler(ctx);

    bool pdl_waited = false;

    if (ctx.is_load_thread()) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" : : "n"(TuningConfig::kProducerRegisters));

        auto producer = ProducerPipeline(ctx);
        if constexpr (Ctx::kIsIndexedGemm) producer.wait_math_epilogue();
        while (scheduler.template get_next_block<Ctx::kIsIndexedGemm>()) {
            debug_kernel_timeout_check(debug_start_clock);
            uint32_t &slice_iters = scheduler.slice_iters;

            if constexpr (Ctx::kIsIndexedGemm) {
                producer.seek_weight(scheduler.expert_id, scheduler.n_block_id, scheduler.k_block_id);
            } else {
                producer.seek(scheduler.expert_id,
                              scheduler.m_block_id,
                              scheduler.n_block_id,
                              scheduler.k_block_id,
                              scheduler.current_shape_m,
                              scheduler.m_offset);
            }
            if constexpr (!Ctx::kIsIndexedGemm) {
                producer.prefetch_stage();
                producer.wait_math_epilogue();
            }
            if constexpr (Ctx::kIsIndexedGemm) {
                producer.wait_stage(0, ProducerPipeline::kUseContinuousRing);
                producer.template load_weight_stage<true, true>(0);
                scheduler.fetch_moe_index_block();
                producer.seek_activation(scheduler.expert_id,
                                         scheduler.m_block_id,
                                         scheduler.k_block_id,
                                         scheduler.current_shape_m,
                                         scheduler.m_offset);
            }
            if constexpr (kUsePdl) {
                if (!pdl_waited) {
                    if constexpr (!kWaitPdlBeforeScheduler) griddepcontrol_wait();
                    if (threadIdx.x == Ctx::kLoadThreadOffset) griddepcontrol_launch_dependents();
                    pdl_waited = true;
                }
            }
            if constexpr (Ctx::kIsIndexedGemm) {
                producer.template load_activation_stage<true, true>(0);
                producer.template commit_stage<true>(0);
            } else {
                producer.wait_stage(0, ProducerPipeline::kUseContinuousRing);
                producer.template load_stage<true, true>(0);
            }
            unroll_for<1, MAX(kNumStages - 1, 2), TuningConfig::kProducerStageUnroll>([&](uint32_t stage_id) {
                producer.wait_stage(stage_id, ProducerPipeline::kUseContinuousRing && stage_id < slice_iters);
                producer.load_stage(stage_id, stage_id < slice_iters);
            });

            constexpr uint32_t kStaticSliceIters = Ctx::kNumKBlocks;
            const uint32_t num_slice_iters = Ctx::kUseStreamK ? slice_iters : kStaticSliceIters;
            auto produce_stage = [&](uint32_t stage_id, uint32_t slice_iter) {
                debug_kernel_timeout_check(debug_start_clock);
                const uint32_t remaining_iters = num_slice_iters - slice_iter;
                if (remaining_iters == 1) producer.load_channel();
                const bool has_next_stage = kNumStages == 2 ? remaining_iters > kNumStages : remaining_iters >= kNumStages;
                producer.wait_stage(stage_id, !ProducerPipeline::kUseContinuousRing || has_next_stage);
                if constexpr (kNumStages == 2) {
                    producer.load_stage(stage_id, has_next_stage);
                } else {
                    producer.load_stage(stage_id + kNumStages - 1, has_next_stage);
                }
            };

            const uint32_t num_full_stage_cycles = num_slice_iters / kNumStages;
            for (uint32_t cycle_id = 0; cycle_id < num_full_stage_cycles; cycle_id++) {
                unroll_for<0, kNumStages, TuningConfig::kProducerStageUnroll>(
                    [&](uint32_t stage_id) { produce_stage(stage_id, cycle_id * kNumStages + stage_id); });
            }
            const uint32_t tail_stage_iters = num_slice_iters % kNumStages;
            unroll_for<0, kNumStages, TuningConfig::kProducerStageUnroll>([&](uint32_t stage_id) {
                if (stage_id < tail_stage_iters) {
                    produce_stage(stage_id, num_full_stage_cycles * kNumStages + stage_id);
                }
            });
            if constexpr (Ctx::kIsIndexedGemm) {
                ctx.row_index_buffer ^= 1;
                producer.wait_math_epilogue();
            }
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" : : "n"(TuningConfig::kConsumerRegisters));

        auto mainloop_arith = MainloopArithmetic();
        auto epilogue_arith = EpilogueArithmetic();
        auto mma = MMA(ctx, mainloop_arith);
        auto epilogue = Epilogue(ctx, epilogue_arith);
        auto consumer = ConsumerPipeline(ctx);
        auto s2r_pipe = S2RMemoryPipeline(ctx, mma, epilogue);

        consumer.arrive(kNumStages);

        while (scheduler.get_next_block()) {
            debug_kernel_timeout_check(debug_start_clock);
            mma.zero_accum();

            uint32_t &slice_iters = scheduler.slice_iters;
            epilogue.seek(scheduler.expert_id, scheduler.m_block_id, scheduler.n_block_id, scheduler.current_shape_m, scheduler.m_offset);
            epilogue.set_streamk_state(scheduler.slice_count, scheduler.slice_id, scheduler.locks_offset);
            s2r_pipe.seek(scheduler.m_offset);

            consumer.wait_stage<true>(kNumStages);
            s2r_pipe.load_stage_iter<true>(consumer.get_stage_id(0), 0);
            mma.transform_b(0, 0);

            constexpr uint32_t kStaticSliceIters = Ctx::kNumKBlocks;
            const uint32_t num_slice_iters = Ctx::kUseStreamK ? slice_iters : kStaticSliceIters;
            auto consume_stage = [&](uint32_t logical_stage_id, uint32_t slice_iter) {
                const uint32_t stage_id = consumer.get_stage_id(logical_stage_id);
                debug_kernel_timeout_check(debug_start_clock);
                PRAGMA_UNROLL
                for (uint32_t warp_iter_id = 0; warp_iter_id < Ctx::kWarpIters; warp_iter_id++) {
                    // Keep register operands live until wait_and_promote while prefetching
                    // the next stage/fragment and delaying scale loads until promotion.
                    if constexpr (Ctx::kWgmmaSplitIssueWait)
                        mma.issue(stage_id, warp_iter_id);
                    else if constexpr (Ctx::kWarpIters == 1)
                        mma.run(stage_id, warp_iter_id);
                    if (warp_iter_id == Ctx::kWarpIters - 1 && slice_iter + 1 < num_slice_iters) {
                        consumer.wait_stage((stage_id + 1) % kNumStages);
                    }
                    if constexpr (!Ctx::kUseWgmma) {
                        if (warp_iter_id == Ctx::kWarpIters - 1) {
                            if constexpr (Ctx::kWarpIters > 1 && ProducerPipeline::kHasStageTmaMBarrier)
                                asm volatile("fence.acq_rel.cta;" ::: "memory");
                            consumer.arrive(stage_id);
                        }
                    }
                    const bool use_late_scale_prefetch = Ctx::kUseWgmmaLateScalePrefetch && warp_iter_id == Ctx::kWarpIters - 1;
                    const bool has_next_fragment = warp_iter_id + 1 < Ctx::kWarpIters || slice_iter + 1 < num_slice_iters;
                    if (has_next_fragment) {
                        if (use_late_scale_prefetch)
                            s2r_pipe.load_stage_iter_data(stage_id, warp_iter_id + 1);
                        else
                            s2r_pipe.load_stage_iter(stage_id, warp_iter_id + 1);
                    }
                    if constexpr (Ctx::kWgmmaSplitIssueWait)
                        mma.wait_and_promote(stage_id, warp_iter_id);
                    else if constexpr (Ctx::kWarpIters > 1)
                        mma.run(stage_id, warp_iter_id);
                    if (has_next_fragment) {
                        if (use_late_scale_prefetch) s2r_pipe.load_stage_iter_scales(stage_id, warp_iter_id + 1);
                        mma.transform_b(((warp_iter_id + 1) % Ctx::kWarpIters) % 2, (warp_iter_id + 1) % Ctx::kWarpIters);
                    }
                    if constexpr (Ctx::kUseWgmma) {
                        if (warp_iter_id == Ctx::kWarpIters - 1) consumer.arrive(stage_id);
                    }
                }
            };

            constexpr uint32_t kStageCycleIters = ProducerPipeline::kUseContinuousRing ? MIN(kNumStages, kStaticSliceIters) : kNumStages;
            const uint32_t num_full_stage_cycles = num_slice_iters / kStageCycleIters;
            for (uint32_t cycle_id = 0; cycle_id < num_full_stage_cycles; cycle_id++) {
                unroll_for<0, kStageCycleIters, TuningConfig::kConsumerStageUnroll>(
                    [&](uint32_t stage_id) { consume_stage(stage_id, cycle_id * kStageCycleIters + stage_id); });
            }
            const uint32_t tail_stage_iters = num_slice_iters % kStageCycleIters;
            unroll_for<0, kStageCycleIters, TuningConfig::kConsumerStageUnroll>([&](uint32_t stage_id) {
                if (stage_id < tail_stage_iters) {
                    consume_stage(stage_id, num_full_stage_cycles * kStageCycleIters + stage_id);
                }
            });

            consumer.wait_channel();
            s2r_pipe.load_channel(scheduler.slice_id);

            if constexpr (kCanOverlapEpilogue) consumer.arrive(kNumStages);
            epilogue.call(mma.final_regs_c_as_ptr());
            // Separate output storage is drained at the next epilogue entry, before reuse.
            if constexpr (TuningConfig::kUseTmaC && kSmemReuseMode != SmemReuseMode::NONE) tma_wait_store_group<0, true>();
            if constexpr (!kCanOverlapEpilogue) consumer.arrive(kNumStages);
            if constexpr (Ctx::kIsIndexedGemm) ctx.row_index_buffer ^= 1;
        }
    }

    // The final tile has no following epilogue entry to drain its TMA reads.
    if constexpr (TuningConfig::kUseTmaC && kSmemReuseMode == SmemReuseMode::NONE) {
        if (ctx.is_math_thread()) tma_wait_store_group<0, true>();
    }
    __syncthreads();
    if constexpr (TuningConfig::kMultiCastSizeA * TuningConfig::kMultiCastSizeB > 1) {
        asm volatile("barrier.cluster.arrive;\n");
        asm volatile("barrier.cluster.wait;\n");
    }
};

class MmaOpClass {
   public:
    using ElementB = FloatingPointType<16, 5, 10>;
    static constexpr MmaType kMmaType = MmaType::WGMMA;
    using MmaShape = Shape<64, 64, 16>;

    using ValTypeC = half;
    using ValTypeD = half;

    static constexpr uint32_t kATypeBits = 16;
    static constexpr uint32_t kBTypeBits = 16;
    static constexpr uint32_t kCTypeBits = 16;
    static constexpr uint32_t kDTypeBits = 16;
    static constexpr bool kNativeMixed = false;

    using BRegisters = uint32_t[4];
    using CRegisters = uint32_t[16];
    using DRegisters = uint32_t[16];

    CUDA_INLINE
    static void fma(uint64_t &desc, uint32_t *b, uint32_t *d, bool pred = true) {
        asm volatile(
            "{\n"
            ".reg .pred p;\n"
            "setp.ne.b32 p, %21, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
            "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n"
            "}\n"
            : "+r"(d[0]),
              "+r"(d[1]),
              "+r"(d[2]),
              "+r"(d[3]),
              "+r"(d[4]),
              "+r"(d[5]),
              "+r"(d[6]),
              "+r"(d[7]),
              "+r"(d[8]),
              "+r"(d[9]),
              "+r"(d[10]),
              "+r"(d[11]),
              "+r"(d[12]),
              "+r"(d[13]),
              "+r"(d[14]),
              "+r"(d[15])
            : "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "l"(desc), "r"((uint32_t)pred));
    };
    CUDA_INLINE
    static void fma(uint64_t &desc, uint64_t &b_desc, uint32_t *d, bool pred = true) {
        asm volatile(
            "{\n"
            ".reg .pred p;\n"
            "setp.ne.b32 p, %18, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
            "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n"
            "}\n"
            : "+r"(d[0]),
              "+r"(d[1]),
              "+r"(d[2]),
              "+r"(d[3]),
              "+r"(d[4]),
              "+r"(d[5]),
              "+r"(d[6]),
              "+r"(d[7]),
              "+r"(d[8]),
              "+r"(d[9]),
              "+r"(d[10]),
              "+r"(d[11]),
              "+r"(d[12]),
              "+r"(d[13]),
              "+r"(d[14]),
              "+r"(d[15])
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
    static constexpr auto kInputQuantMode = InputQuantizationMode::Disabled;
    static constexpr auto kInputScaleGroupSize = 0u;
    static constexpr auto kWeightScaleGroupSize = 0u;
    static constexpr auto kWeightScaleGroupSizeN = 0u;
    static constexpr auto kWeightScaleType = WeightScaleType::CHANNEL;
    static constexpr auto kWeightScale2Type = WeightScale2Type::NONE;
    static constexpr auto kUseIntWeightScale = false;
    static constexpr auto kUseFusedE8m0Scale = false;
    static constexpr auto kHasZeroPoint = false;
    static constexpr auto kIsFpZeroPoint = false;
    static constexpr auto kHasBias = false;
    static constexpr auto kUsePackedKLayout = false;
    static constexpr auto kIsChannelWeightScale = true;
    static constexpr auto kIsBlockWeightScale = false;
    static constexpr auto kIsGroupWeightScale = false;
    static constexpr auto kIsTensorWeightScale = false;
    static constexpr auto kIsChannelWeightScale2 = false;
    static constexpr auto kIsTensorWeightScale2 = false;
    static constexpr auto kHasChannelWeightScale = true;
    static constexpr auto kHasTensorWeightScale = false;
    static constexpr auto kHasInputScale = false;
    static constexpr auto kHasInputScale2 = false;
    static constexpr auto kIsGroupInputScale = false;
    static constexpr auto kIsTokenInputScale = false;
    static constexpr auto kIsTensorInputScale = false;
    static constexpr auto kIsTokenInputScale2 = false;
    static constexpr auto kIsTensorInputScale2 = false;
    static constexpr auto kUseRawWeight = false;
    static constexpr auto kUseFlatWeight = true;
    static constexpr auto kUseLdmatrixDequant = false;
    static constexpr auto kUseNativeDequant = false;
    static constexpr auto kUseBlockScaledMma = false;
    static constexpr auto kMmaScaleGroupSize = 32u;
    static constexpr auto kWeightShapeN = 8192u;
    static constexpr auto kWeightShapeK = 8192u;
};

class ComputeConfig {
   public:
    static constexpr auto kUseF16Accum = true;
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
    static constexpr auto kUseStreamK = true;
    static constexpr auto kWgmmaUseLateAS = false;
    static constexpr auto kWgmmaSplitIssueWait = false;
    static constexpr auto kNumStages = 3u;
    static constexpr auto kProducerStageUnroll = 3u;
    static constexpr auto kConsumerStageUnroll = 3u;
    static constexpr auto kProducerRegisters = 24u;
    static constexpr auto kNumCtasPerSm = 2u;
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
    static constexpr auto kSmemReuseMode = SmemReuseMode::ALL_STAGES;
    static constexpr auto kMultiCastSizeA = 1u;
    static constexpr auto kMultiCastSizeB = 1u;
    static constexpr auto kUsePdl = false;
    static constexpr auto kRasterGroupM = 36u;
    static constexpr auto kEvictWeightsFirst = false;
    static constexpr auto kMmaTypeId = 1u;
    static constexpr auto kUseUmmaSs = false;
    static constexpr auto kNumThreads = 256u;
    static constexpr auto kNumMathThreads = 128u;
    static constexpr auto kNumLoadThreads = 128u;
    static constexpr auto kConsumerRegisters = 232u;
    static constexpr auto kSmemReuseModeId = 2u;
    static constexpr bool kUseNativeLdmatrixDequant = false;
};

using SharedStorageType = SharedStorage<MmaOpClass,
                                        Shape<64, 256, 32>,
                                        Shape<64, 64, 32>,
                                        FloatingPointType<16, 5, 10>,
                                        FloatingPointType<16, 5, 10>,
                                        FloatingPointType<16, 5, 10>,
                                        LayerConfig,
                                        ComputeConfig,
                                        TuningConfig>;

constexpr auto target = humming<MmaOpClass,
                                Shape<0, 8192, 8192>,
                                Shape<64, 256, 32>,
                                Shape<64, 64, 32>,
                                Shape<0, 0, 0>,
                                FloatingPointType<16, 5, 10>,
                                FloatingPointType<16, 5, 10>,
                                FloatingPointType<16, 5, 10>,
                                FloatingPointType<16, 5, 10>,
                                LayerConfig,
                                ComputeConfig,
                                TuningConfig>;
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

void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA line %d: %s\n", line, cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}
#define CHECK(call) check((call), __LINE__)

using TC = TuningConfig;
constexpr int Stages = TC::kNumStages, Smem = sizeof(SharedStorageType);
half *packed, *scale;
int *locks;
CUtensorMap mapA, mapB, mapC, mapS;
__global__ void pack_b(const half *src, half *dst) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = i / N, n = i % N;
    dst[((k / 8) * N + n) * 8 + k % 8] = src[i];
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
void setup(half *a, half *b, half *c) {
    CHECK(cudaMalloc(&packed, K * N * sizeof(half)));
    CHECK(cudaMalloc(&scale, N * sizeof(half)));
    std::vector<half> ones(N, __float2half(1.f));
    CHECK(cudaMemcpy(scale, ones.data(), 2 * N, cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&locks, 65536 * sizeof(int)));
    CHECK(cudaMemset(locks, 0, 65536 * sizeof(int)));
    if constexpr (TC::kUseTmaA) mapA = descriptor(a, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, {K, M}, {2 * K}, {32, BM}, CU_TENSOR_MAP_SWIZZLE_64B);
    if constexpr (TC::kUseTmaB)
        mapB = descriptor(packed,
                          CU_TENSOR_MAP_DATA_TYPE_INT32,
                          {64, N / WN, WN / 16, K / 8, 1},
                          {WN * 16, 256, N * 16, N * K * 2},
                          {64, BN / WN, WN / 16, 4, 1});
    if constexpr (TC::kUseTmaBS)
        mapS = descriptor(scale, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, {16, N / 16, 1, 1}, {32, 2 * N, 2 * N}, {16, BN / 16, 1, 1});
    if constexpr (TC::kUseTmaC)
        mapC = descriptor(c,
                          CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
                          {64, M, N / 64},
                          {2 * N, 128},
                          {64, SharedStorageType::kOutputTileRows, SharedStorageType::kOutputTileColumns / 64},
                          CU_TENSOR_MAP_SWIZZLE_NONE);
}
void finish() {
    CHECK(cudaFree(packed));
    CHECK(cudaFree(scale));
    CHECK(cudaFree(locks));
}
void launch(const half *a, const half *b, half *c) {
    void *pa = const_cast<half *>(a), *pb = packed, *pc = c, *ps = scale, *nil = nullptr;
    unsigned rows = M, top = 1;
    bool expert = false;
    void *args[] = {TC::kUseTmaA ? (void *)&mapA : &pa,
                    TC::kUseTmaB ? (void *)&mapB : &pb,
                    TC::kUseTmaC ? (void *)&mapC : &pc,
                    &nil,
                    &nil,
                    TC::kUseTmaBS ? (void *)&mapS : &ps,
                    &nil,
                    &nil,
                    &nil,
                    &nil,
                    &nil,
                    &nil,
                    &nil,
                    &nil,
                    &locks,
                    &rows,
                    &top,
                    &expert};
    CHECK(cudaLaunchKernel((const void *)target, dim3(Grid), dim3(TC::kNumThreads), args, Smem, nullptr));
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
    pack_b<<<K * N / 256, 256>>>(b, packed);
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
    std::vector<int> counters(65536);
    CHECK(cudaMemcpy(counters.data(), locks, counters.size() * sizeof(int), cudaMemcpyDeviceToHost));
    return ok && std::all_of(counters.begin(), counters.end(), [](int v) { return v == 0; });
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
    CHECK(cudaFuncSetAttribute(target, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem));
    half *a, *b, *c;
    float *ref;
    CHECK(cudaMalloc(&a, M * K * sizeof(half)));
    CHECK(cudaMalloc(&b, K * N * sizeof(half)));
    CHECK(cudaMalloc(&c, M * N * sizeof(half)));
    setup(a, b, c);
    if (argc == 2 && !strcmp(argv[1], "--profile")) {
        init_inputs(a, b, false);
        for (int i = 0; i < 6; ++i) launch(a, b, c);
        CHECK(cudaDeviceSynchronize());
        finish();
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
    finish();
    CHECK(cudaFree(c));
    CHECK(cudaFree(b));
    CHECK(cudaFree(a));
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
