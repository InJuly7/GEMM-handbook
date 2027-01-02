// SPDX-License-Identifier: GPL-3.0-only
// From SM80: nvcc -std=c++17 -O3 -arch=sm_80 -DHGEMM_cp_async main.cu cublas.cu -lcublas -o bench
#include "launch.hpp"

#define FP16_KERNEL gemm
#define FP16_EXTERNAL_REFERENCE
#ifdef FP16_SCRATCH
#include "benchmark.hpp"
#else
#include "../../../../benchmark.hpp"
#endif
