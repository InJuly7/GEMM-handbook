# 从 Humming 分发到 28 个整核还原步骤

[按顺序看单步收益](reports/route.md) · [源码](steps/) · [解码专项](reports/index.md)

## 实际命中的实现

固定 [Humming 2c3631b](https://github.com/vllm-project/humming/tree/2c3631b780f7ae76fccf8f615a392963a483c0dc)。原始 JIT 记录位于本地 `codex-output/mxfp4/original/{config.txt,kernel.cu,cmdline.json}`。本次比较统一用 nvcc 编译独立程序，目标是复现该次实际选中的特化。原 JIT 的 NVRTC 和 ptxas 编译计时不参与这里的比较。

| 执行位置 | 此形状的有效策略 | 正向恢复与反向验证 |
|---|---|---|
| [调度](../../third-party/humming/humming/include/humming/scheduler.cuh#L238) | dense，N 方向连续，78 个常驻 CTA，按 grid 步进 | s04、a01、a32 |
| [共享分块](../../third-party/humming/humming/include/humming/utils/storage.cuh#L182) | CTA 88×256×128，warp 88×32×128，每级 4 个 K32 片段，4 级，输出区独立 | s05、s12、s16、a06、a33、a34、a37 |
| [预排](../../third-party/humming/humming/include/humming/kernel/process.cuh#L230) | NK 权重按 lane 预排，模式 2 重排符号位，分组尺度在 64 列内排布 | a15 对 s20 隔离符号交错，a30 对 a15 隔离片段预排，a14 对 a13 隔离尺度排布 |
| [A 载入](../../third-party/humming/humming/include/humming/memory/g2s_loader/loader_a.cuh#L99) | K 连续、二维 TMA、128 B swizzle，WGMMA 描述符匹配 | s08、s13d、a02、a25、a39 |
| [B 和 BS 载入](../../third-party/humming/humming/include/humming/memory/g2s_pipeline.cuh#L371) | B 采用三维 TMA，BS 采用四维 TMA。每次调度新 tile 时先预取首级 | s09、s10、s13e、s13f、a03、a04、a40、a41 |
| [token 尺度](../../third-party/humming/humming/include/humming/memory/g2s_loader/loader_as.cuh#L294) | 128 位 cp.async。最终版 A/B/BS 已切到 TMA，AS 保留异步拷贝 | s00a 展示传统提交和等待，s07 切到 mbarrier，a24、a35 分离 AS 的异步性与宽度 |
| [生产与消费](../../third-party/humming/humming/include/humming/kernel/humming_ws.cuh#L77) | 一个生产组、两个计算组，相位环，生产者展开 1，消费者展开 4，配额 40/232 | s13、s13a、s14、s15、a07–a10、a21、a23 |
| [片段读取](../../third-party/humming/humming/include/humming/memory/s2r_pipeline.cuh#L76) | 缓存 B 与 BS 的每线程地址，向量取 B，打包取尺度，交替使用寄存器片段 | a11、a12、a38、a42、a13、a31。a28、a29 分别推迟下一片段数据与尺度读取 |
| [融合反量化](../../third-party/humming/humming/include/humming/datatype/dequant_fused.cuh#L16) | 在寄存器内把 E2M1 和分组尺度融合为 E4M3。构造两张表、字节选择、点积取尺度、合并符号 | s00–s03、s18–s20。固定最终调度的 [7 个专项实现](reports/index.md) 另测顺序敏感性 |
| [张量计算](../../third-party/humming/humming/include/humming/mma/wgmma.cuh#L128) | RS 使用寄存器中的 B 和共享中的 A，m64n88k32，FP32 累加。发射与等待分离 | s06、s16、s17、a22、a28、a29 |
| [尾处理](../../third-party/humming/humming/include/humming/epilogue/smem_writer.cuh#L139) | lane 交换转置、预合并 token 与全局尺度、成对 FP16 转换和存储、C 共享异或 | a27、a18、a36、a19、a16 |
| [C 写出](../../third-party/humming/humming/include/humming/epilogue/gmem_writer.cuh#L137) | 按计算组发三维 TMA 写，尾处理可以与下个 tile 重叠，缓冲复用或退出前排空 | s11、s13b、s13c、a05、a17、a20、a26、a37 |

每版的上游行号、kernel-opt-handbook 实验、直接父版、源码、计时、正确性、NCU 指标和目标指令摘要在[各版报告](reports/route.md)。[策略表](tools/strategies.tsv)保存映射，[核验脚本](tools/route.py)校对宏变化和指令。s00 保留已有分块、预排、向量读写和融合尾处理，针对这些共同条件的反向实验在表中单列。此处只讨论固定的 dense 特化。Stream-K、多播、分组路由、UMMA、bias、zero point、SS 路径均未开启。

## 哪些动作必须配套

- **异步完成协议**　传统 cp.async 必须提交、等待并同步 CTA。切到 mbarrier 后需要匹配到达计数、TMA 字节数和相位。少等会提前读共享缓冲，少通知会卡住消费者。TMA 预取位置单独测试。
- **片段坐标**　WGMMA RS 要求 B 的每四个寄存器交换中间两项，A 的物理排布要和描述符一致。切换指令时还要改变 C 的 lane 坐标，否则输出行列错位。具体采用 shuffle 还是共享暂存由 a27 单测。
- **写回与覆盖**　C 共享写入的 XOR 和 TMA 读出描述符必须同时改变。复用最后一级共享缓冲时，必须先等上一笔 TMA 读完。s13c 单独测等待位置，a37 从已经关闭连续环的 a08 出发。
- **块形状**　N 每 128 列对应一个计算组。a34 从 CTA 统一写回版派生，缩小 N 时匹配线程数和映射。K 改动必须同步调整每级传输范围。a25 只改 A 的分片宽度，用两笔 64 B 传输保持相同 K。
- **比较边界**　TMA 关掉后同一张量的 TMA 预取也失去对象。s08–s11 固定关闭预取以分离载入，s13d–s13f 再依次恢复。完整配置上的 a02–a04 包含对应预取的消失，单关预取看 a39–a41。

## 两个容易误读的结果

1. s05 到 s06 的 Tensor 活跃只从约 83% 升到 84%，耗时却下降约 67%。前者的实际目标代码中有 192 条静态 E4M3 解包和 128 条 HMMA，后者使用原生 QGMMA。两套算术路径存在不同的数值误差，不能把这一步全归给异步调度。
2. s15 到 s16 的动态 warp 指令从 268.3 M 降到 197.2 M，但 M88 产生 47 行 tile，末行只有 48 行有效。按 78 个 SM 均分，最忙 SM 从最多 27 个 M64 tile 变为 20 个 M88 tile，对应 1728 和 1760 行工作。多出约 1.85% 与实测回退量级接近。这是尾波解释，单次形状实验无法隔离所有原因。

## 机器码相同的对照

[a12](reports/route/a12_bvec.md) 把 B 的向量读取写成标量表达式，[a38](reports/route/a38_scalar.md) 改成内联 PTX。两版目标编码均与 s20 相同，仍有 17 条静态 LDS.128。[a42](reports/route/a42_volatile.md) 加入 PTX volatile 后才降到 0 条，mixed 平均节时 +0.0237%。该对照同时约束了编译器排序，不能据此认定所有场景下标量与向量读取等价。
