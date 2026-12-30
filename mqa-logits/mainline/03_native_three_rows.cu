// demo-data | 03 原生三行四 wave
// 输入  请求 0, 第 0 行, 有效长度 113153. 逻辑页 1768 映射到物理页 0, scale[0] = 0.001.
// 过程  末页是四页块 442 的首个 wave. 三行共用 K, 另三个 wave 本轮无页, 仍参与初始化.
// 输出  仅 token 113152 有效, CPU 参考值约 0.02522445, 末页 mask 为 [1, 0, 0, 0].
// 来源  LightOp 六阶段基准 reference.hpp, 历史 native3 P128.
// 实验  历史原生模板 <6,3>, P128. 与 v2, v3 同批比较, 独立于编号版的代码继承.
// 入选  S4 对 v2, 全随机 / 零前缀平均节时 +58.060% / +60.384%.
// 批次  gfx938, 1769 页, BS5, HIP event 只计计算与 mask 写入.
// 证据  report/03_native_three_rows.md(原实验 native)
// end demo-data
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Adapted from LightOp's grouped FP8 reference. Inline HIP helpers, byte
// pointers in place of Torch types, and a standalone host-side demo.
// Standalone grouped native FP8 (three rows, four wave64 per CTA).
// Source: grouped native FP8 reference (mqa-six-versions/reference.hpp).
// Build: hipcc -std=c++17 --offload-arch=gfx938 -O3 03_native_three_rows.cu -o native
// Run: ./native [pages=1769] [device=0] [fake_prefix=0] [persistent=128]
#ifndef HIP_ENABLE_WARP_SYNC_BUILTINS
#define HIP_ENABLE_WARP_SYNC_BUILTINS
#endif
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

// E4M3FN bytes -> FP32; used by the CPU reference (and by V1).
__host__ __device__ float decode_fp8(uint8_t x) {
    unsigned exponent = (x >> 3) & 15, mantissa = x & 7;
    if (exponent == 15 && mantissa == 7) return NAN;
    float value;
    if (exponent == 0)
        value = float(mantissa) / 512.f;
    else {
        uint32_t bits = ((exponent + 120) << 23) | (mantissa << 20);
        memcpy(&value, &bits, sizeof(value));
    }
    return (x & 128) ? -value : value;
}

using fp8x8 = uint8_t __attribute__((ext_vector_type(8)));
using fp8x16 = uint8_t __attribute__((ext_vector_type(16)));
using fp32x4 = float __attribute__((ext_vector_type(4)));
using intx2 = int __attribute__((vector_size(8)));
union f8x16_t {
    fp8x16 data;
    struct {
        fp8x8 front, rear;
    };
};
constexpr int kHeadDim = 128, kHeads = 32, kPageSize = 64, WARP_SIZE_GPU = 64, kTokenTile = 16;
inline __host__ __device__ int ceil_div(int a, int b) { return (a + b - 1) / b; }
using v4i = int __attribute__((ext_vector_type(4)));
struct f16x8_t {
    fp8x16 data;
};
constexpr int kTokenWarps = 4, kTokensPerCta = 256;
template <bool is_e4m3 = true>
inline __device__ __forceinline__ void builtin_fp8_mmac(const fp8x8& reg_a, const fp8x8& reg_b, fp32x4& reg_c) {
#if defined(__gfx938__)
    if constexpr (is_e4m3) {
        reg_c = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
            *reinterpret_cast<const intx2*>(&reg_a), *reinterpret_cast<const intx2*>(&reg_b), reg_c, false, false);
    } else {
        reg_c = __builtin_hcu_mmac_f32_16x16x32_bf8_bf8_lit_lts(
            *reinterpret_cast<const intx2*>(&reg_a), *reinterpret_cast<const intx2*>(&reg_b), reg_c, false, false);
    }
#else
    (void)reg_a;
    (void)reg_b;
    (void)reg_c;
#endif
}

inline __device__ void buffer_load_lds_x4(v4i* desc, uint8_t* smem_ptr, int offset) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
    __builtin_amdgcn_raw_buffer_load_lds(*desc,
                                         // Cast address type to which compiler can recognize as lds type.
                                         *(__attribute__((address_space(3))) int**)(&smem_ptr), 16, offset, 0, 0, 0);
#endif
}

template <typename Element, int kHeadDim, int kKvTile>
inline __device__ __forceinline__ void buffer_load_page_tile_lds(const Element* page,
                                                                 const int row_in_page,
                                                                 const int lane_idx,
                                                                 Element* smem_tile) {
    constexpr int kAlignment = 16 / sizeof(Element);
    constexpr int kLoadIter = kKvTile * kHeadDim / (WARP_SIZE_GPU * kAlignment);

    long glob_kv_desc[2];
    glob_kv_desc[0] = *reinterpret_cast<const long*>(&page);
    glob_kv_desc[1] = (static_cast<long>(0x20000) << 32) | 0xFFFFFFFE;
    auto* src = reinterpret_cast<v4i*>(glob_kv_desc);

#pragma unroll
    for (int load_iter = 0; load_iter < kLoadIter; ++load_iter) {
        const int tile_linear_elem = (load_iter * WARP_SIZE_GPU + lane_idx) * kAlignment;
        const int page_linear_elem = row_in_page * kHeadDim + tile_linear_elem;
#if defined(__gfx936__) || defined(__gfx938__)
        auto* lds_ptr = reinterpret_cast<uint8_t*>(smem_tile + load_iter * WARP_SIZE_GPU * kAlignment);
        buffer_load_lds_x4(src, lds_ptr, page_linear_elem * sizeof(Element));
#else
        *reinterpret_cast<f16x8_t*>(smem_tile + tile_linear_elem) =
            *reinterpret_cast<const f16x8_t*>(page + page_linear_elem);
#endif
    }
    __builtin_amdgcn_sched_barrier(0);
}

template <int kGroupedRows, int kRowsPerCta = (kGroupedRows == 1 ? 1 : 2)>
__attribute__((amdgpu_flat_work_group_size(256, 256))) __global__ void paged_mqa_logits_grouped_native_fp8_kernel(
    const uint8_t* q,
    const uint8_t* kv_block,
    const uint64_t kv_cache_stride_bytes,
    const float* weights,
    const uint64_t logits_stride,
    const uint64_t block_table_stride,
    const int* context_lens,
    float* logits,
    const int* block_table,
    int16_t* sparse_mask,
    const int persistent_ctas_per_request) {
    static_assert(kGroupedRows == 1 || (kGroupedRows >= 3 && kGroupedRows <= 6));

#if defined(__gfx938__)
    static_assert(kRowsPerCta >= 1 && kRowsPerCta <= kGroupedRows);
    constexpr int kPairsPerRequest = (kGroupedRows + kRowsPerCta - 1) / kRowsPerCta;
    constexpr int kTileK = 64;
    constexpr int kTileQ = 16;
    constexpr int kQIterations = kHeads / kTileQ;
    constexpr int kKBlocks = kHeadDim / kTileK;
    constexpr int kAlignment = 16;
    constexpr int kQElements = kHeads * kHeadDim;
    constexpr int kGroupQBytes = kRowsPerCta * kQElements;
    constexpr int kGroupWeightElements = kRowsPerCta * kHeads;
    constexpr int kKvStageBytes = kTokenWarps * kTokenTile * kHeadDim;

    const int tid = threadIdx.x;
    const int token_warp = tid / WARP_SIZE_GPU;
    const int lane = tid % WARP_SIZE_GPU;
    // Interleave row groups for each four-page seed.
    const int blocks_per_request = persistent_ctas_per_request * kPairsPerRequest;

    const int request = static_cast<int>(blockIdx.x) / blocks_per_request;
    const int request_block = static_cast<int>(blockIdx.x) - request * blocks_per_request;
    const int cta_seed = request_block / kPairsPerRequest;
    const int pair = request_block - cta_seed * kPairsPerRequest;
    const int group_first_row = request * kGroupedRows;
    const int pair_first_row = group_first_row + pair * kRowsPerCta;
    const int logits_limit = static_cast<int>(logits_stride);

    int row_lengths[kRowsPerCta];
    int pair_max_length = 0;
#pragma unroll
    for (int row = 0; row < kRowsPerCta; ++row) {
        const bool row_active = pair * kRowsPerCta + row < kGroupedRows;
        const int raw_length = row_active ? context_lens[pair_first_row + row] : 0;
        const int length = raw_length < 0 ? 0 : (raw_length > logits_limit ? logits_limit : raw_length);
        row_lengths[row] = length;
        pair_max_length = length > pair_max_length ? length : pair_max_length;
    }

    if (cta_seed * kTokensPerCta >= pair_max_length) {
        return;
    }

    // The four waves share Q and weights until the second barrier.
    extern __shared__ __align__(kHeadDim * 8) uint8_t smem_bytes[];
    auto* smem_q = smem_bytes;
    auto* smem_weights = reinterpret_cast<float*>(smem_q + kGroupQBytes);

    const auto* group_q = q + pair_first_row * kQElements;
    for (int pos = tid * kAlignment; pos < kGroupQBytes; pos += blockDim.x * kAlignment) {
        f8x16_t value{};

        if (pair * kRowsPerCta + pos / kQElements < kGroupedRows) {
            value = *reinterpret_cast<const f8x16_t*>(group_q + pos);
        }

        *reinterpret_cast<f8x16_t*>(smem_q + pos) = value;
    }

    if (tid < kGroupWeightElements) {
        smem_weights[tid] =
            pair * kRowsPerCta + tid / kHeads < kGroupedRows ? weights[pair_first_row * kHeads + tid] : 0.0f;
    }
    __syncthreads();

    const int base_q_lane = lane % kTileQ * kHeadDim + lane / kTileQ * kAlignment;
    const int base_k_lane = lane % kTokenTile * kHeadDim + lane / kTokenTile * kAlignment;
    f8x16_t reg_q[kRowsPerCta][kQIterations][kKBlocks];
    float reg_weights[kRowsPerCta][kQIterations * 4];
#pragma unroll
    for (int row = 0; row < kRowsPerCta; ++row) {
#pragma unroll
        for (int q_iter = 0; q_iter < kQIterations; ++q_iter) {
#pragma unroll
            for (int k_block = 0; k_block < kKBlocks; ++k_block) {
                const int offset = row * kQElements + base_q_lane + q_iter * kTileQ * kHeadDim + k_block * kTileK;
                reg_q[row][q_iter][k_block] = *reinterpret_cast<const f8x16_t*>(smem_q + offset);
            }
#pragma unroll
            for (int item = 0; item < 4; ++item) {
                const int head = q_iter * kTileQ + item * 4 + lane / kTileQ;

                reg_weights[row][q_iter * 4 + item] = smem_weights[row * kHeads + head];
            }
        }
    }
    __syncthreads();

    // Reuse the same LDS for two stages of K, 2 KiB per wave and stage.
    const int num_compute_ctas = ceil_div(pair_max_length, kTokensPerCta);
    for (int chunk = cta_seed; chunk < num_compute_ctas; chunk += persistent_ctas_per_request) {
        const int cta_token_offset = chunk * kTokensPerCta;
        const int wave_token_offset = cta_token_offset + token_warp * kPageSize;
        if (wave_token_offset >= pair_max_length) {
            return;
        }
        auto* smem_kv = smem_bytes;
        const uint64_t shared_block_table_offset = group_first_row * block_table_stride;
        const uint64_t mask_stride = (logits_stride + kTokenTile - 1) / kTokenTile;
        const int physical_page = block_table[shared_block_table_offset + wave_token_offset / kPageSize];
        const auto* page = kv_block + static_cast<int64_t>(physical_page) * kv_cache_stride_bytes;
        const auto* page_scales = reinterpret_cast<const float*>(page + kPageSize * kHeadDim);
        float kv_scales[kPageSize / kTokenTile];
#pragma unroll
        for (int kv_iter = 0; kv_iter < kPageSize / kTokenTile; ++kv_iter) {
            kv_scales[kv_iter] = page_scales[kv_iter * kTokenTile + lane % kTokenTile];
        }
#pragma unroll
        for (int stage = 0; stage < 2; ++stage) {
            auto* smem_warp_stage = smem_kv + stage * kKvStageBytes + token_warp * kTokenTile * kHeadDim;
            buffer_load_page_tile_lds<uint8_t, kHeadDim, kTokenTile>(page, stage * kTokenTile, lane, smem_warp_stage);
        }

#pragma unroll
        for (int kv_iter = 0; kv_iter < kPageSize / kTokenTile; ++kv_iter) {
            const int stage = kv_iter & 1;
            auto* smem_warp_stage = smem_kv + stage * kKvStageBytes + token_warp * kTokenTile * kHeadDim;
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);

            f8x16_t reg_kv[kKBlocks];
#pragma unroll
            for (int k_block = 0; k_block < kKBlocks; ++k_block) {
                reg_kv[k_block] = *reinterpret_cast<const f8x16_t*>(smem_warp_stage + base_k_lane + k_block * kTileK);
            }
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);

            // Refill the consumed stage before computing on its registers.
            if (kv_iter + 2 < kPageSize / kTokenTile) {
                buffer_load_page_tile_lds<uint8_t, kHeadDim, kTokenTile>(page, (kv_iter + 2) * kTokenTile, lane,
                                                                         smem_warp_stage);
            }
            fp32x4 accumulators[kRowsPerCta][kQIterations];
#pragma unroll
            for (int row = 0; row < kRowsPerCta; ++row) {
                for (int i = 0; i < kQIterations; ++i) accumulators[row][i] = {};
            }
#pragma unroll
            for (int k_block = 0; k_block < kKBlocks; ++k_block) {
#pragma unroll
                for (int row = 0; row < kRowsPerCta; ++row) {
#pragma unroll
                    for (int q_iter = 0; q_iter < kQIterations; ++q_iter) {
                        builtin_fp8_mmac<true>(reg_kv[k_block].front, reg_q[row][q_iter][k_block].front,
                                               accumulators[row][q_iter]);
                        builtin_fp8_mmac<true>(reg_kv[k_block].rear, reg_q[row][q_iter][k_block].rear,
                                               accumulators[row][q_iter]);
                    }
                }
            }

            float sums[kRowsPerCta] = {};
#pragma unroll
            for (int row = 0; row < kRowsPerCta; ++row) {
#pragma unroll
                for (int q_iter = 0; q_iter < kQIterations; ++q_iter) {
#pragma unroll
                    for (int item = 0; item < 4; ++item) {
                        sums[row] += fmaxf(accumulators[row][q_iter][item], 0.0f) * reg_weights[row][q_iter * 4 + item];
                    }
                }
#pragma unroll
                for (uint32_t delta = 16; delta <= 32; delta <<= 1) {
                    sums[row] += __shfl_down_sync(0xffffffffffffffff, sums[row], delta);
                }
                sums[row] *= kv_scales[kv_iter];
            }

            const int tile_token_offset = wave_token_offset + kv_iter * kTokenTile;
#pragma unroll
            for (int row = 0; row < kRowsPerCta; ++row) {
                const bool row_active = pair * kRowsPerCta + row < kGroupedRows;
                const int token = tile_token_offset + lane;
                const bool in_range = lane < kTokenTile && token < row_lengths[row];

                const uint64_t nonzero_bits = __ballot(in_range && __float_as_uint(sums[row]) != 0u);
                const int q_idx = pair_first_row + row;
                if (row_active && lane == 0 && tile_token_offset < logits_limit) {
                    sparse_mask[q_idx * mask_stride + tile_token_offset / kTokenTile] =
                        static_cast<int16_t>(nonzero_bits & 0xffffu);
                }
                if (in_range && __float_as_uint(sums[row]) != 0u) {
                    logits[q_idx * logits_stride + token] = sums[row];
                }
            }
        }
    }
#endif
}

// A small deterministic random generator; all versions receive identical data.
static uint32_t random_state = 1;
uint32_t random_u32() {
    random_state = random_state * 1664525u + 1013904223u;
    return random_state;
}
uint8_t random_fp8() {
    uint32_t bits = random_u32();
    return uint8_t((bits >> 24) & 0x80) | uint8_t(0x20 + ((bits >> 16) & 31));  // finite E4M3FN
}
void check(hipError_t status) {
    if (status != hipSuccess) {
        fprintf(stderr, "HIP error: %s\n", hipGetErrorString(status));
        exit(1);
    }
}

int main(int argc, char** argv) {
    // ./native [pages=1769] [device=0] [fake_prefix=0] [persistent=128]
    const int pages = argc > 1 ? atoi(argv[1]) : 1769;
    const int device = argc > 2 ? atoi(argv[2]) : 0;
    const bool fake_prefix = argc > 3 && atoi(argv[3]) != 0;
    if (pages < 1 || pages > 4096) {
        fprintf(stderr, "pages must be in [1,4096]\n");
        return 1;
    }
    check(hipSetDevice(device));
    hipDeviceProp_t prop;
    check(hipGetDeviceProperties(&prop, device));
    if (strncmp(prop.gcnArchName, "gfx938", 6) != 0) {
        fprintf(stderr, "This example requires gfx938.\n");
        return 1;
    }

    // Same workload as the long benchmark: 5 requests, 6 queries each.
    const int requests = 5, queries = requests * 6;
    const int seq = pages * 64, mask_stride = seq / 16;
    const int page_bytes = 64 * 128 + 64 * sizeof(float);  // 8448
    const size_t q_bytes = queries * 32 * 128;
    const size_t k_bytes = size_t(requests) * pages * page_bytes;
    const size_t w_bytes = queries * 32 * sizeof(float);
    const size_t lens_bytes = queries * sizeof(int);
    const size_t table_bytes = size_t(queries) * pages * sizeof(int);
    const size_t out_bytes = size_t(queries) * seq * sizeof(float);
    const size_t mask_bytes = size_t(queries) * mask_stride * sizeof(int16_t);

    // Host buffers: only malloc/free, no Tensor, vector, or input files.
    auto* q = static_cast<uint8_t*>(malloc(q_bytes));
    auto* k = static_cast<uint8_t*>(malloc(k_bytes));
    auto* weights = static_cast<float*>(malloc(w_bytes));
    auto* lens = static_cast<int*>(malloc(lens_bytes));
    auto* table = static_cast<int*>(malloc(table_bytes));
    auto* output = static_cast<float*>(malloc(out_bytes));
    auto* mask = static_cast<int16_t*>(malloc(mask_bytes));
    if (!q || !k || !weights || !lens || !table || !output || !mask) {
        fprintf(stderr, "malloc failed\n");
        return 1;
    }

    for (size_t i = 0; i < q_bytes; ++i) q[i] = random_fp8();
    for (int p = 0; p < requests * pages; ++p) {
        auto* page = k + size_t(p) * page_bytes;
        for (int i = 0; i < 64 * 128; ++i) page[i] = random_fp8();
        auto* scales = reinterpret_cast<float*>(page + 64 * 128);
        for (int i = 0; i < 64; ++i) scales[i] = (1 + random_u32() % 100) / 1000.f;
    }
    for (int i = 0; i < queries * 32; ++i) weights[i] = (int(random_u32() % 2001) - 1000) / 1000.f;
    for (int r = 0; r < queries; ++r) {
        lens[r] = seq - 63 + r % 6;  // 113153..113158 with 1769 pages
        for (int p = 0; p < pages; ++p)
            table[r * pages + p] = (r / 6) * pages + pages - 1 - p;  // shared within request
    }

    // Mode 1 emulates fresh fake-prefill cache: zero K AND scale in the prefix.
    // With 1769 pages: 112640 zero tokens followed by 576 random tokens.
    const int prefix_tokens = fake_prefix && seq > 576 ? seq - 576 : 0;
    if (fake_prefix) {
        for (int req = 0; req < requests; ++req)
            for (int p = 0; p < prefix_tokens / 64; ++p) {
                int physical = table[req * 6 * pages + p];
                memset(k + size_t(physical) * page_bytes, 0, page_bytes);
            }
    }
    printf("native mode=%s prefix_tokens=%d random_suffix_tokens=%d\n",
           fake_prefix ? "fake-prefix" : "random",
           prefix_tokens,
           seq - prefix_tokens);

    // Device buffers: hipMalloc, then copy the random inputs.
    uint8_t *dq, *dk;
    float *dw, *dout;
    int *dlens, *dtable;
    int16_t* dmask;
    check(hipMalloc(&dq, q_bytes));
    check(hipMalloc(&dk, k_bytes));
    check(hipMalloc(&dw, w_bytes));
    check(hipMalloc(&dlens, lens_bytes));
    check(hipMalloc(&dtable, table_bytes));
    check(hipMalloc(&dout, out_bytes));
    check(hipMalloc(&dmask, mask_bytes));
    check(hipMemcpy(dq, q, q_bytes, hipMemcpyHostToDevice));
    check(hipMemcpy(dk, k, k_bytes, hipMemcpyHostToDevice));
    check(hipMemcpy(dw, weights, w_bytes, hipMemcpyHostToDevice));
    check(hipMemcpy(dlens, lens, lens_bytes, hipMemcpyHostToDevice));
    check(hipMemcpy(dtable, table, table_bytes, hipMemcpyHostToDevice));
    check(hipMemset(dout, 0xff, out_bytes));  // sentinel for unwritten output
    check(hipMemset(dmask, 0, mask_bytes));

    const int requested = argc > 4 ? atoi(argv[4]) : 128;
    if (requested < 1 || requested > 4096) return 1;
    const int chunks = ceil_div(pages, kTokenWarps);
    const int persistent = requested < chunks ? requested : chunks;
    const int blocks = (queries / 3) * persistent;
    constexpr int shared = 2 * kTokenWarps * kTokenTile * kHeadDim;
    // First launch is used for the correctness check.
    paged_mqa_logits_grouped_native_fp8_kernel<6, 3><<<blocks, 256, shared>>>(dq, dk, page_bytes, dw, seq, pages, dlens, dout, dtable, dmask, persistent);
    check(hipGetLastError());
    check(hipDeviceSynchronize());
    check(hipMemcpy(output, dout, out_bytes, hipMemcpyDeviceToHost));
    check(hipMemcpy(mask, dmask, mask_bytes, hipMemcpyDeviceToHost));

    // Check the mask everywhere; CPU dot products sample every 4096 tokens
    // plus the first/last valid token, avoiding a huge CPU reference loop.
    int errors = 0, checked = 0;
    float max_error = 0.f;
    for (int r = 0; r < queries; ++r) {
        for (int token = 0; token < seq; ++token) {
            bool keep = (uint16_t(mask[r * mask_stride + token / 16]) >> (token % 16)) & 1;
            uint32_t bits;
            memcpy(&bits, output + r * seq + token, sizeof(bits));
            if ((!keep && bits != 0xffffffffu) || (keep && bits == 0u)) ++errors;
            if (token < prefix_tokens && keep) ++errors;
            if (token >= lens[r]) {
                if (keep) ++errors;
                continue;
            }
            bool prefix_boundary =
                fake_prefix && (token == prefix_tokens - 1 || token == prefix_tokens || token == prefix_tokens + 1);
            if (token != 0 && token != lens[r] - 1 && token % 4096 != 0 && !prefix_boundary) continue;
            const int physical = table[r * pages + token / 64];
            const auto* page = k + size_t(physical) * page_bytes;
            float sum = 0.f;
            for (int head = 0; head < 32; ++head) {
                float dot = 0.f;
                for (int d = 0; d < 128; ++d) {
                    float a = decode_fp8(q[r * 4096 + head * 128 + d]);
                    float b = decode_fp8(page[(token % 64) * 128 + d]);
                    dot = fmaf(a, b, dot);
                }
                sum = fmaf(fmaxf(dot, 0.f), weights[r * 32 + head], sum);
            }
            const auto* scales = reinterpret_cast<const float*>(page + 8192);
            float expected = sum * scales[token % 64];
            float actual = keep ? output[r * seq + token] : 0.f;
            float error = fabsf(actual - expected);
            max_error = fmaxf(max_error, error);
            if (!std::isfinite(actual) || error > 0.002f + 0.002f * fabsf(expected)) ++errors;
            ++checked;
        }
    }
    printf("native correctness=%s errors=%d cpu_samples=%d max_abs_error=%g\n",
           errors ? "FAIL" : "PASS",
           errors,
           checked,
           max_error);
    if (errors) return 2;

    // Simple HIP event timing: kernel only, no Graph or test framework.
    for (int i = 0; i < 5; ++i)
        paged_mqa_logits_grouped_native_fp8_kernel<6, 3><<<blocks, 256, shared>>>(dq, dk, page_bytes, dw, seq, pages, dlens, dout, dtable, dmask, persistent);
    check(hipDeviceSynchronize());
    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    const int repeats = 20, rounds = 5;
    float times[rounds];
    for (int round = 0; round < rounds; ++round) {
        check(hipEventRecord(start));
        for (int i = 0; i < repeats; ++i)
            paged_mqa_logits_grouped_native_fp8_kernel<6, 3><<<blocks, 256, shared>>>(dq, dk, page_bytes, dw, seq, pages, dlens, dout, dtable, dmask, persistent);
        check(hipEventRecord(stop));
        check(hipEventSynchronize(stop));
        check(hipGetLastError());
        float ms;
        check(hipEventElapsedTime(&ms, start, stop));
        times[round] = ms * 1000.f / repeats;
        printf("native round=%d kernel_avg_us=%.3f\n", round, times[round]);
    }
    for (int i = 0; i < rounds; ++i)
        for (int j = i + 1; j < rounds; ++j)
            if (times[j] < times[i]) {
                float t = times[i];
                times[i] = times[j];
                times[j] = t;
            }
    hipFuncAttributes attr;
    check(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(paged_mqa_logits_grouped_native_fp8_kernel<6, 3>)));
    printf(
        "native device=%d arch=%s requests=%d queries=%d pages=%d seq=%d "
        "persistent=%d rounds=%d repeats=%d kernel_median_us=%.3f "
        "vgpr=%d lds=%zu\n",
        device,
        prop.gcnArchName,
        requests,
        queries,
        pages,
        seq,
        persistent,
        rounds,
        repeats,
        times[rounds / 2],
        attr.numRegs,
        attr.sharedSizeBytes + shared);

    check(hipEventDestroy(start));
    check(hipEventDestroy(stop));
    check(hipFree(dq));
    check(hipFree(dk));
    check(hipFree(dw));
    check(hipFree(dlens));
    check(hipFree(dtable));
    check(hipFree(dout));
    check(hipFree(dmask));
    free(q);
    free(k);
    free(weights);
    free(lens);
    free(table);
    free(output);
    free(mask);
    return 0;
}

/*
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
*/
