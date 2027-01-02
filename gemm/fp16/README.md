# FP16 Dense GEMM · 4096 × 8192 × 8192

[返回手册](../../README.md) · [16 版主线源码](mainline/README.md) · [逐版报告](mainline/report/README.md)

从 [SIMT 线程分块](mainline/report/thread_tile_4x8.md) 开始，依次学习共享分块、MMA、异步流水、WGMMA 和 Stream-K。每步只和直接上一版配对。15 步均通过初测和换输入复测。

## 关键结果

H20-3e，78 SM。表中耗时取正序与逆序共 14 个批均值的中位数。

| 版本 | 小整数 ms | 均匀随机 ms | 随机 TFLOP/s |
|---|---:|---:|---:|
| [双槽与 A 首片预取](mainline/report/next_a.md) | 6.0131 | 6.0139 | 91.41 |
| [尾波切分与寄存器预算](mainline/report/stream_64.md) | 3.8692 | 3.8902 | 141.32 |

从 [next_a](mainline/report/next_a.md) 起保持 B 行主序。[共享面板与 WGMMA SS](mainline/report/wgmma_panel.md) 加速 1.438×，[常驻调度](mainline/report/grid_312.md) 加速 1.042×，[尾波切分与寄存器预算](mainline/report/stream_64.md) 加速 1.027×。这些收益来自各步的同批配对。

## 复测

在仓库根目录用 CUDA 12.8 与支持 SM90a 的 GPU 编译。复测其他版本时，替换命令中的 `stream_64.cu`。单独复制时保留 `mainline/` 和 [benchmark.hpp](benchmark.hpp) 的相对位置。公共驱动负责输入生成、cuBLAS 参考、正确性校验和计时。

```bash
mkdir -p codex-output
out=$(mktemp -d "$PWD/codex-output/fp16-XXXXXXXX")
nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a gemm/fp16/mainline/stream_64.cu -lcublas -o "$out/bench"
"$out/bench"
```

主线按[CUDA 代码规范](../../.agents/skills/kernel-tune/references/cuda-style.md)标出每线程元素数、源和目标坐标. 例如 `ld_gmem_A_c` 是 A 的全局读列偏移, `st_smem_A_c` 是共享写列偏移. [dual_async](mainline/dual_async.cu) 在写入和读取共享 A 时使用相同的 XOR 置换. [WGMMA SS](mainline/wgmma_panel.cu) 由整个 warpgroup 通过描述符读取面板.

以 [grid_312](mainline/grid_312.cu#L137) 为例, 文件顶部包含公共头, 底部的 Lambda 直接发射本版 kernel. `Stages` 和 `Smem` 用于记录流水级数及动态共享内存字节数.

```cuda
int main(int argc, char **argv) {
    if (Smem > 49152) configure_smem(gemm_fp16_grid_312, Smem);
    return benchmark(argc, argv, [](auto a, auto b, auto c) {
        dim3 grid(312);
        gemm_fp16_grid_312<<<grid, 256, Smem>>>(a, b, c, M, N, K);
    }, Stages, Smem);
}
```

[stream_64](mainline/stream_64.cu) 还需要存放部分和与计数器的工作区。驱动在计时外准备工作区，kernel 在计时内完成归约。

[许可证](LICENSE)
