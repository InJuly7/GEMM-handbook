// Humming 2c3631b, datatype/dequant_fused.cuh (Apache-2.0). Modified for isolated measurements.
// scalar | parent: none | strategy: baseline
// CUDA 12.8: nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a scalar.cu -o scalar && ./scalar mixed
#include <cuda_fp8.h>
#ifndef HUMMING_EMBED
#include "../benchmark.hpp"
#endif

// Four packed words, each with its own group exponent e in [1,12].
// Signs for the low and high halves occupy bits 3 and 7 of each byte.
__device__ __forceinline__ void decode(const unsigned *q, unsigned *r, unsigned s) {
#pragma unroll
    for (unsigned ld_reg_Q_c = 0; ld_reg_Q_c < 4; ++ld_reg_Q_c) {
        const unsigned ld_reg_S_c = ld_reg_Q_c;
        const unsigned e = (s >> (8 * ld_reg_S_c)) & 255u;
        const unsigned w = q[ld_reg_Q_c];

#pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            unsigned packed = 0;
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned m = (w >> (16 * h + 4 * j)) & 7u;

                // E2M1 subnormals use exponent zero. Apply the internal factor 2^(e-6).
                const float mag = m < 2 ? 0.5f * m : __uint_as_float(((m >> 1) + 126u) << 23 | ((m & 1u) << 22));
                const float scale = __uint_as_float((121u + e) << 23);
                const unsigned byte = __nv_cvt_float_to_fp8(mag * scale, __NV_SATFINITE, __NV_E4M3);

                packed |= byte << (8 * j);
            }
            const unsigned st_reg_R_c = 2 * ld_reg_Q_c + h;
            r[st_reg_R_c] = packed | (((h == 0) ? w << 4 : w) & 0x80808080u);
        }
    }
    // 每线程有两个 16 元素的 RS 片段, 每片交换中间两个 32 位寄存器.
#pragma unroll
    for (unsigned ld_reg_R_c = 0; ld_reg_R_c < 8; ld_reg_R_c += 4) {
        const unsigned st_reg_R_c = ld_reg_R_c;
        const unsigned t = r[ld_reg_R_c + 1];
        r[st_reg_R_c + 1] = r[ld_reg_R_c + 2];
        r[st_reg_R_c + 2] = t;
    }
}

#ifndef HUMMING_EMBED
// 独立解码, N=8192, K=8192, 无 M 维. 整核默认 M=4096, 在寄存器内直接调用 decode.
// fragments = N*K/32 = 2097152. 行号是片段号, 不对应原始 B 的行号.
// q[fragments,4] 为 uint32, 每行 1 个 uint4, 含 32 个 E2M1.
// scales[fragments,4] 为展开的 uint8 指数, 每行 1 个 unsigned.
// out[2,fragments] 为 uint4, 每项含 16 个 E4M3, 两次写回之间相隔 fragments 项.
// grid(8192,1,1), block(256,1,1). 每 CTA 8 个 warp, 每线程独立处理一个片段.
// dim3 grid(fragments / threads);
// transform_b<<<grid, threads>>>(q, scales, out);
__global__ void transform_b(const uint4 *q, const unsigned *scales, uint4 *out) {
    const int fragment = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned r[elems / 4];
    {
        // 每线程一次读 4 个权重字, 一次读 4 个指数. 两者都从行首整行读取.
        const int ld_gmem_Q_r = fragment;
        const uint4 x = q[ld_gmem_Q_r];
        const unsigned in[elems / 8] = {x.x, x.y, x.z, x.w};
        const int ld_gmem_S_r = fragment;
        decode(in, r, scales[ld_gmem_S_r]);
    }
    // 每线程分两行写回, 同一 warp 的 32 个线程在每行写相邻列.
#pragma unroll
    for (int st_gmem_R_r = 0; st_gmem_R_r < elems / 16; ++st_gmem_R_r) {
        const int ld_reg_R_c = st_gmem_R_r * 4;
        const int st_gmem_R_c = fragment;
        out[st_gmem_R_r * fragments + st_gmem_R_c] =
            make_uint4(r[ld_reg_R_c], r[ld_reg_R_c + 1], r[ld_reg_R_c + 2], r[ld_reg_R_c + 3]);
    }
}

int main(int argc, char **argv) {
    return benchmark(argc, argv, [](auto q, auto scales, auto out) {
        dim3 grid(fragments / threads);
        transform_b<<<grid, threads>>>(q, scales, out);
    });
}
#endif
