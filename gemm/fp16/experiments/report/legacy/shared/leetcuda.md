# LeetCUDA FP16 HGEMM，4096 × 8192 × 8192

[提取的 CUDA kernel](../../../src/legacy/shared/pipeline/leetcuda_hgemm.hpp#L34) 取自 [LeetCUDA 的 NN 实现](https://github.com/xlite-dev/LeetCUDA/blob/8cf84d6182d7a540ad882f525ff511f04068bca6/kernels/hgemm/mma/swizzle/hgemm_mma_stage_swizzle.cu#L174-L595)，保留原 kernel，替换启动和测试代码。只依赖 CUDA Toolkit 和 cuBLAS。

固定行主序 `C[4096,8192] = A[4096,8192] × B[8192,8192]`。输入、累加、输出均为 FP16。该启动器只处理完整 tile，未实现尾块。

| 优化 | 实现位置与本次配置 |
|---|---|
| K 维共享内存分块 | [CTA 128×128×32](../../../src/legacy/shared/pipeline/leetcuda_hgemm.hpp#L43)，每轮两次 K=16，沿 K 共 256 轮。3 级缓冲共 50,688 字节。 |
| Swizzle | [A 的共享内存列做 XOR](../../../src/legacy/shared/instructions.hpp#L35)，B 每行补 8 个 half。另启用 block 分条和 warp 内蛇形计算顺序。 |
| MMA | [mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16](../../../src/legacy/shared/instructions.hpp#L22)，[主循环调用](../../../src/legacy/shared/pipeline/leetcuda_hgemm.hpp#L214)。 |
| 异步拷贝 | [cp.async.cg](../../../src/legacy/shared/pipeline/leetcuda_hgemm.hpp#L163) 每线程每次 16 B，[commit_group](../../../src/legacy/shared/pipeline/leetcuda_hgemm.hpp#L180) 后与计算重叠，[wait_group 1](../../../src/legacy/shared/pipeline/leetcuda_hgemm.hpp#L249) 后块同步，收尾等待 0 组。 |
| 全局内存合并读取 | [线程映射](../../../src/legacy/shared/pipeline/leetcuda_hgemm.hpp#L62) 让 A 每两个相邻线程读一行连续 32 B，B 每 16 个线程读一行连续 256 B。[C 用 shuffle 聚合后做 128 位写回](../../../src/legacy/shared/pipeline/leetcuda_hgemm.hpp#L387)，同一条写指令的活跃线程跨行，不是整 warp 连续写。 |

## 复现

在项目根目录运行。公共测试入口见 [main.cu](../../../src/legacy/shared/main.cu)，参考计算见 [cublas.cu](../../../src/legacy/shared/cublas.cu)。

```bash
bash gemm/fp16/tools/legacy/SM80/test.sh test leetcuda_hgemm
```

[拆分后的实测结果](results.md)

## 初次提取时的 H20-3e 实测

CUDA 13.0，grid=(16,32,4)，block=256。每线程 96 个寄存器，无 spill。反汇编确认有 LDGSTS、LDGDEPBAR、DEPBAR、LDSM、HMMA.16816.F16 和 STG.E.128。

两组输入均与 cuBLAS FP32 累加及输出对比全部 33,554,432 个元素。随机小整数 ±1、±2 完全一致。均匀随机数从 [-0.5,0.5) 转为 half 后，相对 L2 误差 0.3318%，低于测试阈值 2%，最大绝对误差 0.4132，无非有限值。

CUDA Event 仅计随机 FP16 输入的自定义 kernel，预热 5 次后测 21 次。中位数 **10.865 ms，50.600 TFLOP/s**，范围 6.988–13.426 ms。启动前该卡利用率 100%，结果含其他任务的调度影响，不能代表独占性能。

[编译日志](../../../../../../codex-output/leetcuda-hgemm/build.log) · [校验和逐次计时](../../../../../../codex-output/leetcuda-hgemm/run.log)
