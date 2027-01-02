// SPDX-License-Identifier: GPL-3.0-only
// Build each entry separately. Reuse the original input generator, reference and launch.
#define main sm80_main
#define HGEMM_register_reuse
#include "../shared/main.cu"
#undef main
#ifdef PREFETCH_256
#define PERSISTENT
#define COPY_TILE(dst, src, bytes) asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(bytes))
#else
#define COPY_TILE CP_ASYNC_CG_L2_128B
#endif
#define LDMATRIX_X2(R0, R1, addr) asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(R0), "=r"(R1) : "r"(addr))
#include "flat_weight.hpp"

#if defined(FLAT_WEIGHT) || defined(PERSISTENT)
#ifdef PERSISTENT
constexpr bool repeat_tiles = true;
#else
constexpr bool repeat_tiles = false;
#endif
constexpr auto selected = hgemm_flat_weight<repeat_tiles>;
#elif defined(LINEAR_WARP)
constexpr auto selected = hgemm_register_reuse<16, 8, 16, 2, 4, 4, 4, 2, 0, 8, 3, false, false>;
#elif defined(LINEAR_GRID)
constexpr auto selected = hgemm_register_reuse<16, 8, 16, 2, 4, 4, 4, 2, 0, 8, 3, false, true>;
#elif defined(REGISTER_REUSE)
constexpr auto selected = gemm;
#else
#error "Select a bridge entry"
#endif

extern "C" void setup() { CHECK(cudaFuncSetAttribute(selected, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem)); }
extern "C" void inputs(half *a, half *b, int exact) { init_inputs(a, b, exact); }
extern "C" void reference(half *a, half *b, float *ref) { reference_gemm(a, b, ref, M, N, K); }
extern "C" void project(half *a, half *b, half *c) {
#if defined(REGISTER_REUSE)
    dim3 grid(Stripe / BN, M / BM, N / Stripe);
    gemm<<<grid, 256, Smem>>>(a, b, c, M, N, K);
#elif defined(FLAT_WEIGHT) || defined(PERSISTENT)
    // clang-format off
    selected<<<repeat_tiles ? 156 : 2048, 256, Smem>>>(a, b, c, M, N, K);
    // clang-format on
#else
    // clang-format off
    selected<<<dim3(64, 32), 256, Smem>>>(a, b, c, M, N, K);
    // clang-format on
#endif
    CHECK(cudaGetLastError());
}
