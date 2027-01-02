# FP16 Dense GEMM · 4096 × 8192 × 8192

[返回仓库](../../README.md) · [主线报告](mainline/report/README.md) · [实验目录](experiments/README.md) · [复测工具](tools/)

**[SM80 GEMM](experiments/report/legacy/shared/README.md)** 的 26 个实现按 [SIMT](experiments/src/legacy/shared/simt/)、[Tensor Core](experiments/src/legacy/shared/tensor_core/)、[异步流水](experiments/src/legacy/shared/pipeline/)和[对照实验](experiments/src/legacy/shared/experiments/)分组，共用 [main.cu](experiments/src/legacy/shared/main.cu) 测试。

**[16 版主线, 终点 stream_64](mainline/README.md)** 从 SIMT 起步，经共享分块、MMA 和异步流水到 WGMMA、Stream-K。所有主线源码都在 [mainline/](mainline/)，按 README 的表格顺序阅读。除 legacy 外, 122 个独立程序各有一份报告。

| 类别 | 逐版报告 | .cu 构成 | 验收范围 |
|---|---|---|---:|
| [FP16 主线](mainline/README.md) | [从 SIMT 到 Stream-K](mainline/report/README.md) | 16 版, 唯一起点 thread_tile_4x8 | 15 步初测和复测均通过 |
| [归档中间版](experiments/src/intermediate/) | [原始顺序与取舍](experiments/report/intermediate/README.md) | 15 版, 保留原始采样 ID | 保留原始顺序 |
| [独立消融](experiments/src/controls/) | [逐项对照](experiments/report/controls/README.md) | 21 个对照 | 逐项记录 |
| [原版还原](experiments/src/restore/) | [还原路径与分支](experiments/report/restore/README.md) | 70 版，含两个起点和一个原版参照 | 按直接基线复测 |

[next_a](mainline/report/next_a.md) 后直接读取行主序 B. [共享面板与 WGMMA SS](mainline/report/wgmma_panel.md) 加速 1.438x, [常驻调度](mainline/report/grid_312.md) 加速 1.042x, [尾波切分与寄存器预算](mainline/report/stream_64.md) 加速 1.027x. [mma_prepacked](experiments/report/intermediate/mma_prepacked.md) 相对 next_a 回退, 移入实验. [同卡重选与消融](experiments/report/reselection/README.md)保留旧分支全部五版的对照. [18 份旧报告](experiments/report/legacy/reports.md)仅供追溯.

## 关键结果

H20-3e，78 SM。M、N、K 顺序固定。表中时间是正序与逆序共 14 个批均值的中位数。

| 版本 | 整数 ms | 均匀随机 ms | 随机 TFLOP/s |
|---|---:|---:|---:|
| [双槽与 A 首片预取](mainline/report/next_a.md) | 6.0131 | 6.0139 | 91.41 |
| [LeetCUDA 原始特化](experiments/report/restore/l_ref.md) | 6.1914 | 6.1920 | 88.78 |
| [LeetCUDA 还原终点](experiments/report/restore/l29_copy_order.md) | 6.1311 | 6.1321 | 89.65 |
| [尾波切分与寄存器预算](mainline/report/stream_64.md) | 3.8692 | 3.8902 | 141.32 |
| [Humming 原版配置实验](experiments/report/restore/h12_stream.md) | 3.9152 | 3.9370 | 139.64 |
| [Humming 方形调优实验](experiments/report/restore/s04_wait.md) | 3.9089 | 3.9287 | 139.94 |

[主线](mainline/report/README.md)每步只与上一版配对. [逐步核验](experiments/report/steps/README.md)共 11 个单项, 3 个双项组合和 1 个三项组合. 不从不同批次的绝对时间推导加速比. [初筛](experiments/report/mainline/validation.md)和 [Humming 单文件实测](experiments/report/standalone/README.md)保留历史配对.

**以下为 LeetCUDA 和 Humming 原版还原实验。** 以下降幅都相对各自的直接父版，依次为正序和逆序。跨版本的降幅不能直接相加。

| 单独检验的变化 | 证据与判断 |
|---|---|
| [A 沿 K 暂存](experiments/report/restore/l03_stage_a.md) → [B 沿 K 暂存](experiments/report/restore/l04_stage_b.md) | A 节时 60.12% / 60.11%，在此基础上 B 再节时 7.66% / 7.64%。[合并访问](experiments/report/restore/l02_lanes.md) 虽然让写扇区减半，但没有稳定提速。 |
| [MMA](experiments/report/restore/l07_mma.md) → [A 的 ldmatrix](experiments/report/restore/l08_ld_a.md) → [B 的 ldmatrix](experiments/report/restore/l09_ld_b.md) | MMA 节时约 54.5%。A 矩阵加载使随机计时从 8.99 降到 8.44 ms，B 改为转置矩阵加载后回升至 8.90 ms。[B 补齐](experiments/report/restore/l10_pad_b.md) 和 [A 异或](experiments/report/restore/l11_xor_a.md) 再将共享读冲突从 604 M 降到 134 M、0.027 M。 |
| [A 的 cp.async](experiments/report/restore/l12_async_a.md) → [B 的 cp.async](experiments/report/restore/l13_async_b.md) | 只换 A 慢约 1.4%，再换 B 节时约 10.1%。[三级缓冲](experiments/report/restore/l18a_slots3.md) 与 [放宽等待](experiments/report/restore/l19_ring3.md) 分开测，后者未稳定提速。[RA 复用](experiments/report/restore/l28_reuse.md) 与直接父版机器指令编码相同。 |
| [WGMMA SS](experiments/report/restore/h03a_ss.md) → [B 列置换](experiments/report/restore/h04_wgmma.md) | 在 64x256 分块上, WGMMA 节时 32.13% / 32.18%. 随后置换 B 没有稳定节时. [生产者与消费者分工](experiments/report/restore/h09_roles.md)节时 0.45% / 0.06%, 低于门槛. |
| [Stream-K 尾波](experiments/report/restore/h11a_atomic.md) → [TMA 归约](experiments/report/restore/h12_stream.md) | 2048 个输出块分给 156 个 CTA, 13 整轮余 20 块. 只对尾波分 K, SM 活跃极差从 3.992% 降至 0.506%, 节时 2.56% / 2.61%. 再改用 TMA 归约只节时 0.04% / 0.05%. |

## 上游策略与还原边界

[覆盖清单](tools/coverage.json) 记录每一项的上游位置、父版、策略 ID、实验变量和观察指标。路线表中的单项变化链接直达本地代码。独立对照从指定父版分叉，阅读时请按父版比较。基线和人为关闭某项功能的对照链接指向上游相应的实现位置。

### LeetCUDA 原版还原实验

锁定 [8cf84d6 的 swizzle 模板](https://github.com/xlite-dev/LeetCUDA/blob/8cf84d6182d7a540ad882f525ff511f04068bca6/kernels/hgemm/mma/swizzle/hgemm_mma_stage_swizzle.cu#L174-L595)，[原始实例](experiments/src/restore/l_ref.cu#L491) 为 NN，CTA 128×128×32，2×4 warp，每 warp 64×32，三段动态共享，A/B padding 为 0/8。原版与还原版都有 50,688 B 动态共享和 16,777,216 条绕过 L1 的 LDGSTS 动态指令。两者代码组织、寄存器分配与指令调度有差异。

| 上游实际执行的路径 | 独立实验 |
|---|---|
| 线程分片、B/C 合并访问、共享复用、16 B 搬运 | l00 → l06，A 和 B 分开。每个 B 列归属必须和 C 的落点一致。 |
| m16n8k16、A/B 片段加载、B 行距、A XOR | l07 → l11。MMA 固有片段排列和指令同版，读写地址必须互逆。 |
| 异步拷贝、缓存策略、L2 提示、分组 | l12 → l17。首次异步拷贝带最小提交、等待和 CTA 屏障，否则跨线程读取可能早于写入完成。额外用 [l13x](experiments/report/restore/l13x_commit.md) 测每 K16 提交，原版每 K32 一组。 |
| 双槽、预取、三槽、等待深度、展开、寄存器流水 | l17a → l23。稳态等待一组仍在途，尾部排空。K32 内及跨 K32 的 A、B 预取分别验证。 |
| 蛇形 MMA、2048 列条带、shuffle、128 位写回、寄存器复用、搬运顺序 | l24 → l29。单独收集时仍用 32 位写，再切换宽写回。 |

### Humming 原版还原实验

这里列的是[实验目录](experiments/src/restore/)的覆盖关系。性能主线未继承此处的 TMA、专职搬运组和其他已分流项。

锁定 [2c3631b](https://github.com/vllm-project/humming/tree/2c3631b780f7ae76fccf8f615a392963a483c0dc)。**上游 Python 入口限制 B 至多 8 位**。[此前的 JIT 对照](experiments/report/legacy/dispatch/README.md) 在实验副本放开 A/B 同为 FP16 的断言并加入行号信息，随机 3.9434 ms。它是另一批次的分发参照，未参与本轮配对判定。现在用独立 CUDA 原语和 LeetCUDA 风格 PTX 宏实现相应路径. 每份源码在自己的 main 中启动 GEMM, 共用参考、校验和计时逻辑, 无需 Humming 头文件或 Python JIT.

[默认还原终点](experiments/src/restore/h12_stream.cu)按该 JIT 特化的实际路径实现. 固定 dense、FP16 累加、无 bias、单位通道尺度、每块 K32。上游的稀疏、MoE、量化、UMMA、FP8 K 批处理及多播分支在此配置未启用。只覆盖该特化，不推断任意尺寸或其他 GPU。

| 上游实际执行的路径 | 独立实验 |
|---|---|
| B 预排、写回与主循环复用共享空间、两级到三级、消费端展开、B 指针步进 | g00 → h00。起点用 HMMA16816 与异步搬运。物理 B 从 N×K 改成 K/8×N×8，预排和读取必须同时匹配。 |
| 常驻网格、CTA 64×256、warp 64×64、四 warp 共同发射 WGMMA、B 列置换 | h01 → h04。SS 读描述符、发射和等待及输出片段必须配套。B 置换同时逆映射输出和尺度。[x04](experiments/report/restore/x04_grid78.md) 只减常驻 CTA 数，[x05](experiments/report/restore/x05_bounds.md) 单测编译时最小块数提示。 |
| mbarrier、TMA A、A 预取、五维 B、通道尺度及其预取、三维 C | h04a → h08。事务字节和屏障配错会导致提前读取或等待不结束。默认专职搬运分支不预取 tensor map 描述符，数据预取为 A 和尺度，flat B 不触发。 |
| 生产与消费分工、生产端展开、24/232 寄存器预算、M 分组 36、尾波分 K、TMA reduce.add | h09 → h12。先建立生产和消费两组各 128 线程的空满协议，再改变预算。首段发布、后续累加和锁复位缺一会丢部分和或阻塞。 |
| 默认分支消融与方形调优 | [x01](experiments/report/restore/x01_plain_a.md) 单独取消 A 的 64 B swizzle，[x02](experiments/report/restore/x02_plain_c.md) 单独取消 C 的 128 B swizzle，[x03](experiments/report/restore/x03_early_scale.md) 只提前发射尺度载入。s00 → s04 从 h01 分出，固定 128×128、cp.async，依次隔离 SS、组内写回、列置换、Stream-K、分组 8 和拆分等待。 |

## 复测

**只测一个 kernel** 进入源码所在目录按文件头编译. 122 个程序共用 [benchmark.hpp](benchmark.hpp) 做初始化、cuBLAS 参考、校验与计时. 预排 B 的版本另用 [packed.hpp](packed.hpp). 每份源码在 GEMM 上方标明输入输出、线程分工和实际启动参数.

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

[stream_64](mainline/stream_64.cu) 的 Lambda 还用到尾波部分和与计数器. [h12_stream](experiments/src/restore/h12_stream.cu) 则传入 TMA 描述符和锁. 两者都在计时外准备工作区, 在 kernel 内完成归约.

需要单独拷出时, 在仓库根目录执行以下命令. 将 `grid_312.cu` 的路径换成任一常规源码, 或直接给出[消融补丁](experiments/report/steps/README.md)名 (如 `panel_b`). 工具保留相对路径并打印输出文件名.

```bash
export OUT="$(mktemp -d codex-output/fp16-one-XXXXXXXX)"
src=$(python3 -B gemm/fp16/tools/materialize.py gemm/fp16/mainline/grid_312.cu "$OUT")
nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a "$src" -lcublas -lcuda -o "$OUT/bench"
"$OUT/bench"
"$OUT/bench" --profile
```

常规计时与 `--profile` 分开执行. 后者对随机输入启动 6 次 GEMM, 便于 NCU 跳过前 5 次. 换输入时可给 nvcc 加 `-DFP16_SEED_A=0x51ab03f7u -DFP16_SEED_B=0xc26ed941u`. 保持同批所有候选的种子一致. 旧协作式启动见 [legacy](experiments/report/legacy/standalone/README.md).

在仓库根目录使用 CUDA 12.8、cuBLAS、CUDA Driver API 和支持 sm_90a 的 GPU。测量环境为 nvcc 12.8.93、驱动 580.105.08、NCU 2025.1.1。执行以下命令只跑 16 个保留版本的正确性和计时。

```bash
export OUT="codex-output/fp16-quick-$(date +%s)"
PROFILE=0 bash gemm/fp16/tools/run.sh mainline
```

只跑单版时，在 `mainline` 后加源码路径，例如 `gemm/fp16/mainline/mma.cu`。主线计时可用以下命令校验。单版运行只检查该实现. 下方批次校验需要 16 版完整日志. 主线校验按保留基线重配, 需要源码树中的中间版检查历史差分, 无需编译中间版.

```bash
python3 -B gemm/fp16/tools/check.py mainline --timing-only --out "$OUT"
```

计时检查在 `$OUT/mainline` 生成逐步 JSON 和日志. 默认代码使用固定种子, 重新运行只复核原输入. 新输入的重编译和交叉验证见[初筛](experiments/report/mainline/validation.md)和[分步复测](experiments/report/steps/README.md). 复测历史版本用对应的 `leet` 或 `humming` 批次, 例如仅测 12 用 `PROFILE=0 bash gemm/fp16/tools/run.sh leet gemm/fp16/experiments/src/intermediate/12_async_b.cu`.

**复测归档失败实验 next_a 到 mma_prepacked** 在同一张空闲卡上测交付源码和仅替换两枚输入种子的副本. 每组都运行正逆序和 A/A, 校验输出、GPU、运行顺序、源码和目标指令. 结果写入新的 `$OUT/transition.json`, 与手册签名快照隔离.

```bash
export OUT="codex-output/fp16-transition-$(date +%s)"
CUDA_VISIBLE_DEVICES=0 bash gemm/fp16/tools/transition.sh
python3 -B gemm/fp16/tools/transition.py "$OUT"
```

**当前主线 16 版** 采集 NCU 需性能计数器权限和 [KDA](https://github.com/InJuly7/kda) 和 [kernel-opt-handbook](https://github.com/InJuly7/kernel-opt-handbook)，分别位于 `third-party/kda` 和 `third-party/kernel-opt-handbook`. 将 NCU 的 extras/python 放在 PYTHONPATH 中. 另开输出目录. 新采集只生成实测摘要, 不覆盖手册或替代新输入复测.

```bash
export OUT="codex-output/fp16-mainline-$(date +%s)"
bash gemm/fp16/tools/run.sh mainline
bash gemm/fp16/tools/analyze.sh mainline
python3 -B gemm/fp16/tools/report.py --track mainline --out "$OUT"
```

上述命令按现行基线写 `$OUT/report/mainline.md`. 可加 `--page async_a` 单列该版. 源码头保留原始测量 ID 和直接基线, 当前路径和顺序以[主线表](mainline/README.md)为准.

**按历史分组运行 116 版** `all` 依次测 leet, humming, leet_experiments 和 experiments, 写 `$OUT/report/all.md`. 与主线有 11 版重合. 两组命令合计覆盖 121 版. 另有归档 [wgmma_wide](experiments/src/intermediate/wgmma_wide.cu) 独立采集, 在源码目录按文件头命令编译运行, 详见[重选证据](experiments/report/reselection/README.md).

```bash
export OUT="codex-output/fp16-history-$(date +%s)"
bash gemm/fp16/tools/run.sh all
bash gemm/fp16/tools/analyze.sh all
python3 -B gemm/fp16/tools/report.py --out "$OUT"
```

**如何核对历史数据** [迁移清单](tools/driver_manifest.json)记录最初采样版和当前 Lambda 版的源码、公共头、补丁和 GEMM 指令指纹. 16 个主线文件和 19 个补丁变体按每线程元素数改写后, 在 H20 上用 CUDA 12.8 和 `sm_90a` 编译, GEMM 指令编码与改写前逐一相同. 报告保留原批次的计时和 NCU 数据, 采样热点行号对应当时的源文件. 新采集的 `source.sha` 同时记录源码及依赖头, 旧二进制需重新构建.

**历史复算** [失败实验的同卡样本](experiments/report/mainline/transition.json)单独保存, 与旧批次分开复算. 在仓库根目录使用完整的 `codex-output/fp16` 归档和[分步采集](experiments/report/steps/measurements.json), Humming 当前实现改用[单文件快照](experiments/report/standalone/measurements.json). [配对记录](experiments/report/mainline/README.md)保留批次, 计时与现行门槛判定. 下面的命令依次重建单页和对应记录, 路线, 原始顺序与配对索引, 或全部归档报告. 生成前核对原始计时与 KDA 数据签名. 现行主线仅 thread_tile_4x8 起算. [重选快照](experiments/report/reselection/measurements.json)保存新增实测. `--page 12` 只重建归档中间版及对应记录.

```sh
python3 -B gemm/fp16/tools/report.py --page vector_b
python3 -B gemm/fp16/tools/report.py --indexes
python3 -B gemm/fp16/tools/report.py
```

- **正确性**　逻辑输入为行主序 A[M,K]、B[K,N]，输出 C[M,N]。种子为 `0x12345678` 和 `0x9abcdef0`。先用 NaN 填充 C，计时前后对 33,554,432 项逐项比对 cuBLAS FP32 累加。±1、±2 输入要求完全一致。均匀随机数在 [−0.5, 0.5) 生成后转 FP16，要求无非有限值且相对 L2 ≤ 0.02，各版最大误差见对应报告。stream_64 还检查 176 个计数器复位. Humming 还校验 65,536 个锁已清零。
- **独立计时**　每版每组输入预热 5 次，CUDA Event 测 7 批，每批 3 次。按正序、逆序、A/A 正序、A/A 逆序分别启动进程。不锁频，记录设备时钟，保留正常缓存。排除初始化、权重预排、描述符、参考和 profiler。吞吐用 2MNK 计算。
- **加速判定** 单序节时为 1 - 候选中位数 / 基线中位数. G 为两序节时的等权平均, 等效加速比为 1 / (1 - G). [检查脚本](tools/check.py)对 mainline 按现行规则判定, 原始全批次另保留历史单步校验. 主线报告按[现行规则](../../.agents/skills/kernel-tune/scripts/compare.py)复算主测和保护组, 不将历史保留视为独立复测通过.
- **NCU 与 KDA**　对均匀随机单独采样。过滤目标函数，跳过 5 次取第 6 次，full、kernel replay、base 时钟、每轮清缓存，见 [采集命令](tools/run.sh)。每版原始指标 2133 或 2134 项，KDA 有效 118/123。设备指标列表缺少 UTCHMMA、tensor memory、UTCMMA、ICC 和 GCC 指令请求相关的 5 项，未补零。NCU 全量采集另提示 6 个 CTC 收发派生项不可用。参见[计数器定义](mainline/report/metrics.md)。PC 占比无法直接换算为节时。
- **证据**　Humming 单文件证据见[批次清单](experiments/report/standalone/README.md). 改写前的计时、编译、SASS、NCU、KDA 和边判定保存在本地 `codex-output/fp16/{leet,leet_experiments,humming,experiments}`，补测在同级 `extra`、`last` 和 `paired`。该目录由 Git 忽略。逐版 Markdown 保留范围、配对原始批均值、A/A 中位数、噪声、热点、哈希和计数器。代码来源及许可见 [LeetCUDA](experiments/src/legacy/shared/LICENSE) 和 [Humming](../../third-party/humming/LICENSE)。
