// SPDX-License-Identifier: GPL-3.0-only
#pragma once

// Select one implementation per translation unit with -DHGEMM_<name>.
#if defined(HGEMM_simt_half2)
#include "simt/simt_half2.hpp"
constexpr int Stages = 0, BPad = 0;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_simt_half2;
#elif defined(HGEMM_simt_coalesced)
#include "simt/simt_coalesced.hpp"
constexpr int Stages = 0, BPad = 0;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_simt_coalesced;
#elif defined(HGEMM_smem_tiling)
#include "simt/smem_tiling.hpp"
constexpr int Stages = 1, BPad = 0;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_smem_tiling;
#elif defined(HGEMM_vectorized_copy)
#include "simt/vectorized_copy.hpp"
constexpr int Stages = 1, BPad = 0;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_vectorized_copy;
#elif defined(HGEMM_mma)
#include "tensor_core/mma.hpp"
constexpr int Stages = 1, BPad = 0;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_mma;
#elif defined(HGEMM_ldmatrix)
#include "tensor_core/ldmatrix.hpp"
constexpr int Stages = 1, BPad = 0;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_ldmatrix;
#elif defined(HGEMM_smem_padding)
#include "tensor_core/smem_padding.hpp"
constexpr int Stages = 1, BPad = 8;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_smem_padding;
#elif defined(HGEMM_smem_swizzle)
#include "tensor_core/smem_swizzle.hpp"
constexpr int Stages = 1, BPad = 8;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_smem_swizzle;
#elif defined(HGEMM_cp_async)
#include "pipeline/cp_async.hpp"
constexpr int Stages = 1, BPad = 8;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_cp_async;
#elif defined(HGEMM_cp_async_cg)
#include "experiments/cp_async_cg.hpp"
constexpr int Stages = 1, BPad = 8;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_cp_async_cg;
#elif defined(HGEMM_l2_prefetch)
#include "experiments/l2_prefetch.hpp"
constexpr int Stages = 1, BPad = 8;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_l2_prefetch;
#elif defined(HGEMM_smem_double_buffer)
#include "pipeline/smem_double_buffer.hpp"
constexpr int Stages = 2, BPad = 8;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_smem_double_buffer;
#elif defined(HGEMM_multistage_pipeline)
#include "pipeline/multistage_pipeline.hpp"
constexpr int Stages = 3, BPad = 8;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_multistage_pipeline;
#elif defined(HGEMM_register_double_buffer)
#include "pipeline/register_double_buffer.hpp"
constexpr int Stages = 3, BPad = 8;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_register_double_buffer<16, 8, 16, 2, 4, 4, 4, 2, 0, BPad, Stages, BlockSwizzle, false>;
#elif defined(HGEMM_warp_swizzle)
#include "experiments/warp_swizzle.hpp"
constexpr int Stages = 3, BPad = 8;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_warp_swizzle<16, 8, 16, 2, 4, 4, 4, 2, 0, BPad, Stages, BlockSwizzle, true>;
#elif defined(HGEMM_block_swizzle)
#include "experiments/block_swizzle.hpp"
constexpr int Stages = 3, BPad = 8;
constexpr bool BlockSwizzle = true;
constexpr auto gemm = hgemm_block_swizzle<16, 8, 16, 2, 4, 4, 4, 2, 0, BPad, Stages, BlockSwizzle, true>;
#elif defined(HGEMM_collective_store)
#include "experiments/collective_store.hpp"
constexpr int Stages = 3, BPad = 8;
constexpr bool BlockSwizzle = true;
constexpr auto gemm = hgemm_collective_store<16, 8, 16, 2, 4, 4, 4, 2, 0, BPad, Stages, BlockSwizzle, true>;
#elif defined(HGEMM_register_reuse)
#include "experiments/register_reuse.hpp"
constexpr int Stages = 3, BPad = 8;
constexpr bool BlockSwizzle = true;
constexpr auto gemm = hgemm_register_reuse<16, 8, 16, 2, 4, 4, 4, 2, 0, BPad, Stages, BlockSwizzle, true>;
#elif defined(HGEMM_single_register_buffer)
#include "pipeline/single_register_buffer.hpp"
constexpr int Stages = 3, BPad = 8;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_single_register_buffer<16, 8, 16, 2, 4, 4, 4, 2, 0, BPad, Stages, BlockSwizzle, false>;
#elif defined(HGEMM_leetcuda_hgemm)
#include "pipeline/leetcuda_hgemm.hpp"
constexpr int Stages = 3, BPad = 8;
constexpr bool BlockSwizzle = true;
constexpr auto gemm = hgemm_mma_m16n8k16_mma2x4_warp4x4x2_stages_dsmem_swizzle_kernel<16, 8, 16, 2, 4, 4, 4, 2, 0, BPad, Stages, BlockSwizzle, true>;
#elif defined(HGEMM_split_commit)
#include "experiments/split_commit.hpp"
constexpr int Stages = 1, BPad = 8;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_split_commit;
#elif defined(HGEMM_double_buffer_ca)
#include "experiments/double_buffer_ca.hpp"
constexpr int Stages = 2, BPad = 8;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_double_buffer_ca;
#elif defined(HGEMM_multistage_ca)
#include "experiments/multistage_ca.hpp"
constexpr int Stages = 3, BPad = 8;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_multistage_ca;
#elif defined(HGEMM_warp_collective_store)
#include "experiments/warp_collective_store.hpp"
constexpr int Stages = 3, BPad = 8;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_warp_collective_store<16, 8, 16, 2, 4, 4, 4, 2, 0, BPad, Stages, BlockSwizzle, true>;
#elif defined(HGEMM_warp_no_prefetch_hint)
#include "experiments/warp_no_prefetch_hint.hpp"
constexpr int Stages = 3, BPad = 8;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_warp_no_prefetch_hint<16, 8, 16, 2, 4, 4, 4, 2, 0, BPad, Stages, BlockSwizzle, true>;
#elif defined(HGEMM_warp_async_ca)
#include "experiments/warp_async_ca.hpp"
constexpr int Stages = 3, BPad = 8;
constexpr bool BlockSwizzle = false;
constexpr auto gemm = hgemm_warp_async_ca<16, 8, 16, 2, 4, 4, 4, 2, 0, BPad, Stages, BlockSwizzle, true>;
#else
#error "Select a kernel, for example -DHGEMM_cp_async"
#endif

constexpr int BM = 128, BN = 128, TileK = 32;
constexpr int Smem = Stages * TileK * (BM + BN + BPad) * sizeof(half);
