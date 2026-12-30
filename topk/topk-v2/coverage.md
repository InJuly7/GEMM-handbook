# 从父提交到 TopK v2

[结论](README.md) · [逐版报告](reports/route.md) · 76 版父子、源码、上游行号与课程映射（本地） · [复测](methods.md)

## 实际入口

固定 [236bc3a6](https://github.com/maxiaobetter/sglang-das/commit/236bc3a6ced0abc3bb79f025cdd46e0946796759)，直接父版 [9a0f4fa2](https://github.com/maxiaobetter/sglang-das/commit/9a0f4fa266292d293f55f0d6357a353f4df624fd)。范围是本次改动的 HCU 精确 Ragged Top2048。早已有的全局索引升序和低下标优先语义作为两端共同约束。

1. [DSA 分发](https://github.com/maxiaobetter/sglang-das/blob/236bc3a6ced0abc3bb79f025cdd46e0946796759/python/sglang/srt/layers/attention/dsa/dsa_topk_backend.py#L139) 选 SGL_KERNEL、V2、RAGGED、非空输出偏移、无 batch_idx_list。gfx938 上进一步要求 K=2048、FP32 分数、列连续、行跨度为 4 的倍数、首地址 16 B 对齐，元数据同设备、连续 int32。默认分发实测（本地）中，三个分发环境变量均未设置，fused 和 V2 均开启。C 用例各启动一次选择和修复 kernel，1,753,088 个索引全部一致。CP 分支、paged、Top512 和 LightOp 旧回退均不在这条路径上。
2. [Python 包装](https://github.com/maxiaobetter/sglang-das/blob/236bc3a6ced0abc3bb79f025cdd46e0946796759/python/sglang/kernels/ops/attention/dsv4/topk.py#L153) 进入 SGLang 自有 JIT。已在容器私有目录从最新 LightOp 构建并导入，见 版本与 JIT 日志（本地）。旧容器安装包与用户共享源码保持原状。
3. [设备入口 K](https://github.com/maxiaobetter/sglang-das/blob/236bc3a6ced0abc3bb79f025cdd46e0946796759/python/sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh#L804) 清空队列首个 int32，再发 topk_ragged_kernel&lt;false,true&gt; 和 topk_repair_kernel。每 CTA 1024 线程，launch_bounds 第二参数为 2。按窗口长度加起点余数选择 Register2、Register4 或 Streaming。C 全部走 Streaming。
4. [实现 I](https://github.com/maxiaobetter/sglang-das/blob/236bc3a6ced0abc3bb79f025cdd46e0946796759/python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/topk_impl.cuh#L947) 把分数舍入到 FP16 后按 12 位粗键找阈值桶，最终用 FP32 有序键保精度。归一化有符号零，NaN 排在负无穷后。同分优先低下标，取满后按索引升序输出。短行直接加偏移并用 −1 补齐。

## 提交新增策略

表中数字是 K、I 和 Python 包装 P 的目标提交行号。机器可读清单（本地） 逐版链接上游、独立源码和对应课程。课程 ID 代表相关机制。队列行标记、FP16 中点以及桶内名次协议在课程里没有完全相同的例子，分别用本章 r03、r11、y_hint 补证，未新增策略 ID。

| 位置 | 还原实验 | 剪裁和反证 |
|---|---|---|
| K310–330、K832–846、P134 | [r01 扩网格](reports/r01.md)、[r02 扩队列](reports/r02.md)、[r03 省行标记](reports/r03.md)、[r22 限网格](reports/r22.md) | 分开网格和容量。初期均不过线。后移到 [q09](reports/q09.md) 单独扩大网格节时 17.694%。[q10](reports/q10.md) 到 [q12](reports/q12.md) 再恢复其余三项仍不过线 |
| I754–825、I899、I995、K284 | [r04 提前入队](reports/r04.md)、[r05 写提示](reports/r05.md) | p01 只发布超限标志。单写提示 [y_hint](reports/y_hint.md) 仅 +0.012%，不设主线站点 |
| I540–627 | [r06 基数选择](reports/r06.md)、[r07 对齐宽读](reports/r07.md)、[r08 合票](reports/r08.md)、[r09 分片](reports/r09.md)、[r10 XOR](reports/r10.md)、[r11 缩窄](reports/r11.md) | p02–p05 为单直方图、无 XOR。[8 位](reports/x_bits8.md) 及保持四项分工的标量读 [x](reports/x_scalar4.md)、[y](reports/y_scalar4.md) 单列。p05 将提示交给实际消费者，clean 中相对 y_hint 再省 13.518% |
| I542–551、I629–687 | [r12 位图](reports/r12.md)、[r13 严格胜者列表](reports/r13.md)、[r14 四字](reports/r14.md)、[r15 平面排列](reports/r15.md)、[r16 展开](reports/r16.md) | [x_noballot](reports/x_noballot.md) 与 [x_separate](reports/x_separate.md) 分开验证造位与存储。p06/p07 是首轮重建，q06 从 p05 改用独立 LDS、原子置位。复测 [z_vote](reports/z_vote.md)、[z_union](reports/z_union.md) 均不过线。r14 原为 +0.375%，换父版后 q08 达 +0.759% |
| I968–992 | [r17 线程内热桶](reports/r17.md)、[r18 组内归约](reports/r18.md) | C 溢出行首尾异桶，两步均移出。H 同输入单独比较，收益集中在 r17。[y_hot](reports/y_hot.md) 是组合复核，不做单项归因 |
| K292–300、I480–538 | [r19 固定四字](reports/r19.md)、[r20 转置](reports/r20.md)、[r21 按长分发](reports/r21.md) | C 只有 6 行走快路，另用 F、S、M 覆盖四字、一字和两字。主线沿用父版单字循环 |

## 父版保留了什么

- **两遍 Streaming。** 第一遍预取与向量读见 [x_late1](reports/x_late1.md)、[x_scalar1](reports/x_scalar1.md)，第二遍见 [x_late2](reports/x_late2.md)、[x_scalar2](reports/x_scalar2.md)。各自先取消预取，再对比标量读。阈值依赖整行计数，若直接省略收集，未溢出行会缺少胜者位置。[x_allscan](reports/x_allscan.md) 将全部非短行交给修复，跳过了目标的快路，只作算法对照。
- **粗筛和排名。** [11 位粗桶](reports/x_coarse11.md)、[初始清零](reports/h_histwrite.md)、[读桶](reports/h_histread.md)、[跨组前缀](reports/x_serial.md) 与 [block_rank](reports/z_rank.md) 单测。普通标量写被重新合并，强制 [分写](reports/h_histwrite_forced.md)、[分读](reports/h_histread_forced.md) 后核对 128 位 LDS 指令。z_rank 私有存储 164 B，不能把整段回退全归给扫描。
- **按长度选路。** [R 上关 Register2](reports/x_reg2.md)、[T 上关 Register4](reports/x_reg4.md)、[P 上关快路早退](reports/x_noexit.md)。修复循环早退见 [y_norepairbreak](reports/y_norepairbreak.md) 和 [z_exit](reports/z_exit.md)。C 末列为必选值，不能指望节省最后一个窗口。
- **同步和容量。** I702–725 的 4096 桶与候选区生命周期分离。选择实测 27,392 B，恰好等于 K292 的预算，另开直方图将多 16,384 B。快路复用失效区，单字位图连同前缀需额外 4,224 B，四字需 16,512 B。tie.values 与 tie.handle 在精排时同时存活，重叠会覆盖尚未读取的候选。修复阶段另有余量，可合法分配独立位图，已做消融。
- **位图协议。** 若先合并再裁剪，低位同分项可能挤掉末列严格胜者。若在裁剪写回与 atomicOr 之间移除屏障，其他线程可能覆盖已合并的位。转置的写入、读取和合并需共用映射。FP16 负中点的下界为开区间，粗桶不是 FP32 的位前缀。C 有一个严格更大的无穷值，桶内只需第 2047 名。p05 的提示生产和消费是一项缩窄协议，缺失时必须回到四轮全键。

## 宿主优化与原版证据

| 宿主代码 | 验证边界 |
|---|---|
| P128–190 · 线程、流和队列缓存 | [JIT 验证](tools/jit.py) 实测不同线程独立、相同线程复用、超过 2 MiB 不复用。上游测试覆盖异流、捕获私有队列、截断队列、重放和并发 Graph |
| P153 · 可选输出 | 上游覆盖非法形状、类型、设备、非连续和重叠。JIT 原始计时（本地） 在 3 号卡分别测预分配和新分配，设备事件中位数 4289.65 / 4273.17 μs，CPU 提交中位数 20.69 / 25.40 μs。单序，不据此判断收益 |
| K837 · 按当前设备缓存修复块数，backend 364 · 缓存架构 | JIT 在 gfx938 运行，设备端还原按实测 72 CU 限为 576 块。后端调用、K=1024 拒绝和默认开关见 JIT（本地）。未测跨设备切换开销 |
| [indexer 1627–1765](https://github.com/maxiaobetter/sglang-das/blob/236bc3a6ced0abc3bb79f025cdd46e0946796759/python/sglang/srt/layers/attention/dsa/dsa_indexer.py#L1627) · 全覆盖直接返回，部分覆盖保留缓冲 | 原测试（本地） 包含 CPU 模拟的 indexer 契约和 HCU Ragged 分发。未运行模型服务，不推导端到端节时 |

[独立验收](acceptance/README.md) 比对 r00、r22 的设备主体与两端 Git 对象。独立程序将公共 HIP 类型、向量访存和 shuffle 包装内联，去掉 TVM、Python 与未选的 cluster 入口，保留设备实现、模板实参和网格规则。没有声称提取版与 JIT 二进制相同。
