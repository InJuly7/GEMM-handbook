// SPDX-License-Identifier: GPL-3.0-only
// c08_permute | m08_stream | layout-transform | 终点只开启 B 列置换与对应逆映射
// Humming 2c3631b (Apache-2.0), dense FP16 specialization. Driver adapted from SM80 (GPL-3.0).
// nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a --expt-relaxed-constexpr -Ithird-party/humming/humming/include FP16/humming/controls/c08_permute.cu
// -lcublas -o bench
// ./bench
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#define HUMMING_DEBUG_KERNEL 0
constexpr int BM = 64, BN = 256, WN = 64, Grid = 156;
#include <humming/utils/all.cuh>
#include <humming/memory/g2s_loader/loader_b.cuh>

// Dense K32 tiles. Compute each B address from its K and N coordinates.
template <class Context>
struct ReadB {
    Context &ctx;
    const int4 *b;
    unsigned k0, n0;
    CUDA_INLINE ReadB(Context &ctx) : ctx(ctx), b(static_cast<const int4 *>(ctx.params.b)) {}
    CUDA_INLINE void seek(unsigned, unsigned n_tile, unsigned k_tile) {
        n0 = n_tile * BN;
        k0 = k_tile * 4;
    }
    template <bool Advance = true>
    CUDA_INLINE void load(unsigned stage, void *) {
        constexpr unsigned threads = Context::kNumLoadThreads;
        static_assert((BN * 4) % threads == 0);
        const unsigned dst = ctx.smem_stage_b_addr(stage);
#pragma unroll
        for (unsigned i = 0; i < BN * 4 / threads; ++i) {
            const unsigned index = threads * i + ctx.load_thread_id();
            const unsigned n = index / 256 * 64 + index % 64, slab = index % 256 / 64;
            const unsigned col = n0 + n, k = k0 + slab;
            const unsigned src = k * 8192 + col;
            legacy_load_pred<true, int4, 0, false>(b + src, dst + (slab * BN + G2SMemoryLoaderB<Context>::permute_wgmma_ss_row(n)) * 16, true);
        }
        if constexpr (Advance) k0 += 4;
    }
};
#define G2SMemoryLoaderB ReadB
#include <humming/kernel/common.cuh>
#undef G2SMemoryLoaderB
template <class Base>
struct PlainColumns : Base {
    using Base::Base;
    static constexpr bool kUseWgmmaCpAsyncNPermute = true;
    static constexpr bool kUseWgmmaSsNLayout = false;
};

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
#define HUMMING_PRODUCER_STAGE_UNROLL 1
#define HUMMING_CONSUMER_STAGE_UNROLL 3
#define HUMMING_NUM_CTAS_PER_SM 2
#define HUMMING_UMMA_NUM_DEQUANT_WARPGROUPS 1
#define HUMMING_UMMA_CTA_GROUP_SIZE 1
#define HUMMING_UMMA_SPLIT_ASYNC_LOADS 0
#define HUMMING_OUTPUT_CHUNK_ROWS 0
#define HUMMING_USE_WARP_SPEC 0
#define HUMMING_USE_TMA 0
#define HUMMING_USE_TMA_A 0
#define HUMMING_USE_TMA_AS 0
#define HUMMING_USE_TMA_AS2 0
#define HUMMING_USE_TMA_B 0
#define HUMMING_USE_TMA_C 0
#define HUMMING_USE_TMA_BS 0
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
#define HUMMING_NUM_THREADS 128
#define HUMMING_NUM_MATH_THREADS 128
#define HUMMING_NUM_LOAD_THREADS 128
#define HUMMING_SMEM_REUSE_MODE_ID 0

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
__global__ __launch_bounds__(TuningConfig::kNumThreads,
                             TuningConfig::kNumCtasPerSm) void humming(const half *A, const half *B, half *C, const half *scale, int *locks) {
    constexpr uint32_t kNumStages = TuningConfig::kNumStages;

    using SharedStorage = SharedStorage<MmaOpClass, BlockShape, WarpShape, ElementA, ElementQB, ElementBS, LayerConfig, ComputeConfig, TuningConfig>;
    using Ctx = PlainColumns<KernelContext<MmaOpClass,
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
                                           TuningConfig>>;
    using Scheduler = Scheduler<Ctx>;
    using ProducerPipeline = ProducerPipeline<Ctx>;
    using ConsumerPipeline = ConsumerPipeline<Ctx>;
    using MainloopArithmetic = MainloopArithmetic<Ctx>;
    using EpilogueArithmetic = EpilogueArithmetic<Ctx>;
    using MMA = Mma<Ctx, MainloopArithmetic>;
    using Epilogue = EpiloguePipeline<Ctx, MMA, EpilogueArithmetic>;
    using S2RMemoryPipeline = S2RMemoryPipeline<Ctx, MMA, Epilogue>;

    extern __shared__ int4 shared_memory[];
    auto &smem = *reinterpret_cast<SharedStorage *>(shared_memory);

    const KernelParams
        params{4096, 1, false, A, B, nullptr, nullptr, scale, nullptr, nullptr, C, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, locks};
    auto ctx = Ctx(smem, params);

    auto mainloop_arith = MainloopArithmetic();
    auto epilogue_arith = EpilogueArithmetic();
    auto mma = MMA(ctx, mainloop_arith);
    auto epilogue = Epilogue(ctx, epilogue_arith);
    auto producer = ProducerPipeline(ctx);
    auto consumer = ConsumerPipeline(ctx);
    auto s2r_pipe = S2RMemoryPipeline(ctx, mma, epilogue);

    __syncthreads();
    auto scheduler = Scheduler(ctx);

    while (scheduler.template get_next_block<Ctx::kIsIndexedGemm>()) {
        mma.zero_accum();
        __syncthreads();

        const uint32_t num_slice_iters = scheduler.slice_iters;
        producer.seek(scheduler.expert_id,
                      scheduler.m_block_id,
                      scheduler.n_block_id,
                      scheduler.k_block_id,
                      scheduler.current_shape_m,
                      scheduler.m_offset);
        s2r_pipe.seek(scheduler.m_offset);

        epilogue.seek(scheduler.expert_id, scheduler.m_block_id, scheduler.n_block_id, scheduler.current_shape_m, scheduler.m_offset);
        epilogue.set_streamk_state(scheduler.slice_count, scheduler.slice_id, scheduler.locks_offset);

        producer.template load_stage<true, true>(0);
        unroll_for<1, MAX(kNumStages - 1, 2), TuningConfig::kProducerStageUnroll>(
            [&](uint32_t stage_id) { producer.load_stage(stage_id, stage_id < num_slice_iters); });

        consumer.template wait_stage<true>(kNumStages);
        s2r_pipe.template load_stage_iter<true>(0, 0);
        mma.transform_b(0, 0);

        auto consume_stage = [&](uint32_t stage_id, uint32_t slice_iter) {
            const uint32_t remaining_iters = num_slice_iters - slice_iter;
            if (remaining_iters == 1) producer.load_channel();
            PRAGMA_UNROLL
            for (uint32_t warp_iter_id = 0; warp_iter_id < Ctx::kWarpIters; warp_iter_id++) {
                static_assert(Ctx::kWarpIters == 2);
                if (warp_iter_id == 1 && remaining_iters > 1) consumer.wait_stage((stage_id + 1) % kNumStages);
                s2r_pipe.load_stage_iter(stage_id, warp_iter_id + 1);
                mma.run(stage_id, warp_iter_id);
                if (warp_iter_id == 0) {
                    __syncthreads();
                    if constexpr (kNumStages > 2) producer.load_stage(stage_id + kNumStages - 1, remaining_iters >= kNumStages);
                }
                mma.transform_b(((warp_iter_id + 1) % Ctx::kWarpIters) % 2, (warp_iter_id + 1) % Ctx::kWarpIters);
            }
            if constexpr (kNumStages == 2) {
                producer.load_stage(stage_id, remaining_iters > kNumStages);
            }
        };

        const uint32_t num_full_stage_cycles = num_slice_iters / kNumStages;
        for (uint32_t cycle_id = 0; cycle_id < num_full_stage_cycles; cycle_id++) {
            unroll_for<0, kNumStages, TuningConfig::kConsumerStageUnroll>(
                [&](uint32_t stage_id) { consume_stage(stage_id, cycle_id * kNumStages + stage_id); });
        }
        const uint32_t tail_stage_iters = num_slice_iters % kNumStages;
        unroll_for<0, kNumStages, TuningConfig::kConsumerStageUnroll>([&](uint32_t stage_id) {
            if (stage_id < tail_stage_iters) {
                consume_stage(stage_id, num_full_stage_cycles * kNumStages + stage_id);
            }
        });
        consumer.wait_channel();
        s2r_pipe.load_channel(scheduler.slice_id);
        __syncthreads();
        epilogue.call(mma.final_regs_c_as_ptr());
    }

    __syncthreads();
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
    static constexpr auto kProducerStageUnroll = 1u;
    static constexpr auto kConsumerStageUnroll = 3u;
    static constexpr auto kNumCtasPerSm = 2u;
    static constexpr auto kUmmaNumDequantWarpgroups = 1u;
    static constexpr auto kUmmaCtaGroupSize = 1u;
    static constexpr auto kUmmaSplitAsyncLoads = false;
    static constexpr auto kOutputChunkRows = 0u;
    static constexpr auto kUseWarpSpec = false;
    static constexpr auto kUseTma = false;
    static constexpr auto kUseTmaA = false;
    static constexpr auto kUseTmaAS = false;
    static constexpr auto kUseTmaAS2 = false;
    static constexpr auto kUseTmaB = false;
    static constexpr auto kUseTmaC = false;
    static constexpr auto kUseTmaBS = false;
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
    static constexpr auto kNumThreads = 128u;
    static constexpr auto kNumMathThreads = 128u;
    static constexpr auto kNumLoadThreads = 128u;
    static constexpr auto kSmemReuseModeId = 0u;
    static constexpr bool kUseNativeLdmatrixDequant = false;
};

using SharedStorageType = SharedStorage<MmaOpClass,
                                        Shape<BM, BN, 32>,
                                        Shape<64, WN, 32>,
                                        FloatingPointType<16, 5, 10>,
                                        FloatingPointType<16, 5, 10>,
                                        FloatingPointType<16, 5, 10>,
                                        LayerConfig,
                                        ComputeConfig,
                                        TuningConfig>;

constexpr auto target = humming<MmaOpClass,
                                Shape<0, 8192, 8192>,
                                Shape<BM, BN, 32>,
                                Shape<64, WN, 32>,
                                Shape<0, 0, 0>,
                                FloatingPointType<16, 5, 10>,
                                FloatingPointType<16, 5, 10>,
                                FloatingPointType<16, 5, 10>,
                                FloatingPointType<16, 5, 10>,
                                LayerConfig,
                                ComputeConfig,
                                TuningConfig>;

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

__global__ void pack_b(const half *src, half *dst) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = i / N, n = i % N;
    dst[((k / 8) * N + n) * 8 + k % 8] = src[i];
}
void setup(half *a, half *b, half *c) {
    CHECK(cudaMalloc(&packed, K * N * sizeof(half)));
    CHECK(cudaMalloc(&scale, N * sizeof(half)));
    std::vector<half> ones(N, __float2half(1.f));
    CHECK(cudaMemcpy(scale, ones.data(), 2 * N, cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&locks, 65536 * sizeof(int)));
    CHECK(cudaMemset(locks, 0, 65536 * sizeof(int)));
}
void finish() {
    CHECK(cudaFree(packed));
    CHECK(cudaFree(scale));
    CHECK(cudaFree(locks));
}
void launch(const half *a, const half *b, half *c) {
    void *args[] = {&a, &packed, &c, &scale, &locks};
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
