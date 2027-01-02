# SM80 · LeetCUDA FP16 HGEMM

> 历史实验。部分版本合并了多项变化。请从 [FP16 单项实验与测试报告](../../../../README.md) 查看直接父版、未提速版本及原版覆盖。

[14 份主线报告](../reports.md) · [从第一版开始读](reports/simt_half2.md) · [直接看 cp.async 的对照](reports/cp_async.md)

**只看一个文件，选 [cp_async.hpp](../../../src/legacy/shared/pipeline/cp_async.hpp)。** 它把合并读取、K 分块、共享内存 swizzle、MMA 和异步拷贝放在同一个循环里。[提交后立即等待](../../../src/legacy/shared/pipeline/cp_async.hpp#L41)，便于先看懂数据流。要看搬运如何跟计算重叠，读 [LeetCUDA 原版](../../../src/legacy/shared/pipeline/leetcuda_hgemm.hpp#L180)。

| 阶段 | 先读 | 关注的问题 |
|---|---|---|
| [SIMT 访存](../../../src/legacy/shared/simt/) | [simt_coalesced](../../../src/legacy/shared/simt/simt_coalesced.hpp) → [smem_tiling](../../../src/legacy/shared/simt/smem_tiling.hpp) | 相邻线程读哪些地址？K=32 的数据如何在 CTA 内复用？ |
| [Tensor Core](../../../src/legacy/shared/tensor_core/) | [mma](../../../src/legacy/shared/tensor_core/mma.hpp) → [smem_swizzle](../../../src/legacy/shared/tensor_core/smem_swizzle.hpp) | 如何装载矩阵片段？为什么 A 用 XOR、B 补 8 列？ |
| [异步流水](../../../src/legacy/shared/pipeline/) | [cp_async](../../../src/legacy/shared/pipeline/cp_async.hpp) → [register_double_buffer](../../../src/legacy/shared/pipeline/register_double_buffer.hpp) | 何时提交和等待？如何在计算当前片段时预取下一片段？ |

[experiments/](../../../src/legacy/shared/experiments/) 单独收纳缓存策略、提交粒度、warp 和 CTA 调度、写回等 12 个对照实现。阅读顺序与性能对比的父子关系分开，严格配对见[实测结果](results.md)。

[原版的五个优化点](leetcuda.md) · [下一步优化方向与 NCU 证据](report.md) · [26 个实现的运行日志](../../../../../../codex-output/sm80-stages/evidence/logs/)

下一章 [从 MMA 到 Humming 的独立 CUDA 实现](../standalone/README.md)，继续逐版阅读 WGMMA、Stream-K 和 M 向分组。[Humming 配置实验](../dispatch/README.md)保留了早期对照。

## 运行

在项目根目录执行。单个实现按文件名选择，省略 `.hpp`。批量运行可指定目录名。

```bash
bash gemm/fp16/tools/legacy/SM80/test.sh test cp_async
bash gemm/fp16/tools/legacy/SM80/series.sh test tensor_core
```

**实测设备为 H20-3e（SM90）。** SM80 已编译并检查 SASS，尚未在 A100 上计时。

<details>
<summary>公共文件与手动编译</summary>

| 路径 | 内容 |
|---|---|
| `<阶段>/<实现名>.hpp` | 一个 CUDA kernel 函数 |
| [instructions.hpp](../../../src/legacy/shared/instructions.hpp) | 公共 PTX 指令和 swizzle 等辅助函数 |
| [launch.hpp](../../../src/legacy/shared/launch.hpp) | 按编译选项选择一个实现，设置模板参数、分块和共享内存大小 |
| [main.cu](../../../src/legacy/shared/main.cu) | 用 Lambda 启动所选实现, [benchmark.hpp](../../../../benchmark.hpp) 负责初始化、全量校验、预热与计时 |
| [cublas.cu](../../../src/legacy/shared/cublas.cu) | 创建和释放 cuBLAS 句柄，计算 FP32 参考结果 |

也可以在 SM80 目录直接编译。下面用 H20，A100 改用 `-arch=sm_80`。

```bash
cd gemm/fp16/experiments/src/legacy/shared
nvcc -std=c++17 -O3 -lineinfo -arch=sm_90 -DHGEMM_cp_async main.cu cublas.cu -lcublas -o bench
./bench
```

</details>

<details>
<summary>上游版本、实现细节与测试口径</summary>

[上游源码](https://github.com/xlite-dev/LeetCUDA/blob/8cf84d6182d7a540ad882f525ff511f04068bca6/kernels/hgemm/mma/swizzle/hgemm_mma_stage_swizzle.cu#L174-L595) 固定在 `xlite-dev/LeetCUDA@8cf84d6182d7a540ad882f525ff511f04068bca6`，对应[提取的 kernel](../../../src/legacy/shared/pipeline/leetcuda_hgemm.hpp)。上游 `kernels/hgemm/hgemm.py` L198–208、L232–249、L836–842 选择 NN、stages=3、swizzle=True，默认 stride=N/4=2048。CUDA 包装层 L808–854 的 case 3 进入 L760–782 的宏。上游独立 main 示例另选了 2 级。

最终特化为 `hgemm_mma_m16n8k16_mma2x4_warp4x4x2_stages_dsmem_swizzle_kernel<16,8,16,2,4,4,4,2,0,8,3,true,true>`。固定 CTA 128×128，8 个 warp，每 warp 64×32，沿 K 处理 256 个 32 元素分块。每个 stage 有两个 K=16 面板。动态共享内存为 3×32×(128+136)×2 = 50,688 B。grid 从 (64,32,1) 改为 (16,32,4) 时 CTA 总数仍为 2,048。

| 上游行号 | 变化和先修 | 应观察的证据 |
|---|---|---|
| 187–215、229–264 | simt_half2 先固定输出映射与线程工作量。simt_coalesced 改 B/C 列映射，smem_tiling 协作搬运，vectorized_copy 每线程拷贝 8 个半精度值 | 读请求、扇区与动态 LD/ST 指令分开看 |
| 275–306、384–412 | mma 保留输入布局，手工组装 MMA 片段。ldmatrix 才替换为矩阵加载 | HFMA2 → HMMA，再出现 LDSM |
| 121–167、238–260、833–834 | smem_padding 只给 B 加 8 列。smem_swizzle 让 A 的行号 bit 2 控制列号 bit 3，写和读成对改变 | 共享加载 bank 冲突和每块占用 |
| 229–268、310–455 | cp_async–multistage_pipeline 分离异步搬运、缓存策略、两级和三级流水。single_register_buffer 固定上游循环结构，register_double_buffer 才引入寄存器双缓冲 | LDGSTS、提交等待、屏障和寄存器 |
| 184–186、389–391、562–595 | warp_swizzle 蛇形遍历，block_swizzle CTA 分条，collective_store shuffle 写回，register_reuse 复用 RA | L2 命中、写扇区、寄存器和编译结果 |

A 由相邻两线程读取连续 32 B，B 由连续 16 线程读取 256 B。最终 C 的 128 位写回在同一指令中跨行，不能据向量宽度断言写访问完全合并。每版的策略 ID、父版和收益假设见文件头及[演进表](results.md)。

## 测量口径

- NN 行主序 `A[4096,8192] × B[8192,8192] → C[4096,8192]`，三个行跨度均为 8192 个 half，cudaMalloc 起始地址，16 B 对齐，无掩码。输入、累加、输出均为 FP16，覆盖写入。SIMT 每次 FMA 和 MMA 每个 K=16 片段的舍入位置不同。
- 两个种子为 `0x12345678`、`0x9abcdef0`。整数 ±1、±2 要求完全一致。均匀随机输入从 [-0.5,0.5) 转 half，要求相对 L2 ≤ 2%。预填 NaN，对 33,554,432 个结果逐个检查有限性，参考用 cuBLAS FP32 累加和输出计算 Cᵀ=BᵀAᵀ。
- 正常计时沿用输入缓冲区，5 次预热后连续 7 批，每批 3 个完整 launch，CUDA Event 差值除以 3。每轮独立进程，按正序、逆序、A/A 重跑。独立计时不锁共享设备时钟，100 ms 采样记录频率，计时和 NCU 分开。
- 对每条边、每组输入分别计算 A/A 噪声。取同一版本各轮中位数的极差除以其中位数，再取父子两侧较大值。用 [check_step.py](../../../../../../.agents/skills/kernel-decompose/scripts/check_step.py) 检查两轮各自降幅，两组输入都通过才接受。分支的局部通过不跨接主线。

</details>

## 批量复现

在项目根目录执行。使用 CUDA Toolkit、cuBLAS 和一张空闲的可见 GPU。每次完整复测使用新的输出目录。

```bash
export OUT="$PWD/codex-output/sm80-rerun/evidence"
bash gemm/fp16/tools/legacy/SM80/reproduce.sh
python3 gemm/fp16/tools/legacy/SM80/verify.py codex-output/sm80-rerun
```

如需采集 NCU，在上面的 `reproduce.sh` 后加 `--profile`，确保有计数器权限，随后执行 `bash gemm/fp16/tools/legacy/SM80/analyze.sh codex-output/sm80-rerun`。分析时将 Nsight Compute 的 `extras/python` 加入 PYTHONPATH。

[双架构 SASS](../../../../../../codex-output/sm80-stages/sass.json) · [相邻性能判定](../../../../../../codex-output/sm80-stages/edges/) · [历史名称对照](../../../../../../codex-output/sm80/kernel-names.json)
