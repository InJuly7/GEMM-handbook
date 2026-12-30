# FP16 Dense GEMM · 4096 × 8192 × 8192

**只读性能主线，选 [LeetCUDA 16 版](leet/README.md) 或 [Humming 9 版](humming/README.md)。** 两条主线都从各自基线逐版派生，对照和原版还原实验单独保留。全目录 116 个独立程序各有一份报告。只计 GEMM，Humming 权重已预排。

| 路线 | 逐版报告 | .cu 构成 | 稳定加速 / 对比数 |
|---|---|---|---:|
| [LeetCUDA 性能主线](leet/mainline/) | [从 SIMT 到双槽预取](reports/leet.md) | 16 个版本含起点 | 13 / 15 |
| [LeetCUDA 对照](leet/controls/) | [逐项消融](reports/leet.md#独立消融实验) | 12 个对照 | 3 / 12 |
| [LeetCUDA 原版还原实验](leet/experiments/) | [从 SIMT 到原版策略](reports/leet_experiments.md) | 33 个还原版本含起点，1 个提交粒度对照，1 个原版参照 | 17 / 33 |
| [Humming 性能主线](humming/mainline/) | [单步节时和协同证据](reports/humming.md) | 9 个版本含起点 | 5 / 8 |
| [Humming 消融](humming/controls/) | [独立消融](reports/humming.md#独立消融实验) | 9 个独立对照 | 0 / 9 |
| [Humming 原版还原实验](humming/experiments/) | [默认分发及方形调优](reports/experiments.md) | 24 个原版路径版本含起点，6 个方形分支，5 个消融 | 12 / 34 |

每条链从自己的基线开始。只在相同实验批次内按直接父版归因，不计算跨链单项收益。旧版 [18 份报告](legacy/docs/reports.md) 留作历史记录。

## 关键结果

H20-3e，78 SM。M、N、K 顺序固定。表中时间是正序与逆序共 14 个批均值的中位数。

| 版本 | 整数 ms | 均匀随机 ms | 随机 TFLOP/s |
|---|---:|---:|---:|
| [LeetCUDA 主线终点](reports/p15_next_a.md) | 6.0131 | 6.0139 | 91.41 |
| [LeetCUDA 原始特化](reports/l_ref.md) | 6.1914 | 6.1920 | 88.78 |
| [LeetCUDA 还原终点](reports/l29_copy_order.md) | 6.1311 | 6.1321 | 89.65 |
| [Humming 新主线终点](reports/m08_stream.md) | 3.9382 | 3.9684 | 138.53 |
| [Humming 原版配置实验](reports/h12_stream.md) | 3.9407 | 3.9597 | 138.84 |
| [Humming 方形调优实验](reports/s04_wait.md) | 3.9061 | 3.9248 | 140.07 |

LeetCUDA 主线将异步搬运顺序改为先 B 后 A，分别节时 **+2.784%** 和 **+6.253%**。双槽重叠只节时 +0.430%，加入 A 首片预取后再节时 **+7.774%**。终点关闭重叠会慢 8.931%，详见[保留证据](leet/README.md)。

Humming 主线单独复测，WGMMA 平均节时 **32.48%**，随后 Stream-K 节时 **2.27%**。按两轮随机节时的未舍入均值筛选。只有节时严格大于 +0.5% 且通过 A/A 稳定性检查才直接入选。其余改动（包括慢于父版 0.5% 以上的回退）须有可验证的协同或必要依赖，否则归入实验。

**以下为 LeetCUDA 和 Humming 原版还原实验。** 以下降幅都相对各自的直接父版，依次为正序和逆序。跨版本的降幅不能直接相加。

| 单独检验的变化 | 证据与判断 |
|---|---|
| [A 沿 K 暂存](reports/l03_stage_a.md) → [B 沿 K 暂存](reports/l04_stage_b.md) | A 节时 60.12% / 60.11%，在此基础上 B 再节时 7.66% / 7.64%。[合并访问](reports/l02_lanes.md) 虽然让写扇区减半，但没有稳定提速。 |
| [MMA](reports/l07_mma.md) → [A 的 ldmatrix](reports/l08_ld_a.md) → [B 的 ldmatrix](reports/l09_ld_b.md) | MMA 节时约 54.5%。A 矩阵加载使随机计时从 8.99 降到 8.44 ms，B 改为转置矩阵加载后回升至 8.90 ms。[B 补齐](reports/l10_pad_b.md) 和 [A 异或](reports/l11_xor_a.md) 再将共享读冲突从 604 M 降到 134 M、0.027 M。 |
| [A 的 cp.async](reports/l12_async_a.md) → [B 的 cp.async](reports/l13_async_b.md) | 只换 A 慢约 1.4%，再换 B 节时约 10.1%。[三级缓冲](reports/l18a_slots3.md) 与 [放宽等待](reports/l19_ring3.md) 分开测，后者未稳定提速。[RA 复用](reports/l28_reuse.md) 与直接父版机器指令编码相同。 |
| [WGMMA SS](reports/h03a_ss.md) → [B 列置换](reports/h04_wgmma.md) | 在 64×256 分块上，WGMMA 节时 32.22% / 32.38%。随后置换 B 没有稳定节时。[生产者与消费者分工](reports/h09_roles.md) 虽让屏障样本占比下降，整核仍慢约 0.24%。 |
| [Stream-K 尾波](reports/h11a_atomic.md) → [TMA 归约](reports/h12_stream.md) | 2048 个输出块分给 156 个 CTA，13 整轮余 20 块。只对尾波分 K，SM 活跃极差从 5.82% 降至 0.63%，节时 4.30% / 4.35%。再换成 TMA 归约只节时 0.18% / 0.13%。 |

## 上游策略与还原边界

[覆盖清单](tools/coverage.json) 记录每一项的上游位置、父版、策略 ID、实验变量和观察指标。路线表中的单项变化链接直达本地代码。独立对照从指定父版分叉，阅读时请按父版比较。基线和人为关闭某项功能的对照链接指向上游相应的实现位置。

### LeetCUDA 原版还原实验

锁定 [8cf84d6 的 swizzle 模板](https://github.com/xlite-dev/LeetCUDA/blob/8cf84d6182d7a540ad882f525ff511f04068bca6/kernels/hgemm/mma/swizzle/hgemm_mma_stage_swizzle.cu#L174-L595)，[原始实例](leet/experiments/l_ref.cu#L484) 为 NN，CTA 128×128×32，2×4 warp，每 warp 64×32，三段动态共享，A/B padding 为 0/8。原版与还原版都有 50,688 B 动态共享和 16,777,216 条绕过 L1 的 LDGSTS 动态指令。两者代码组织、寄存器分配与指令调度有差异。

| 上游实际执行的路径 | 独立实验 |
|---|---|
| 线程分片、B/C 合并访问、共享复用、16 B 搬运 | l00 → l06，A 和 B 分开。每个 B 列归属必须和 C 的落点一致。 |
| m16n8k16、A/B 片段加载、B 行距、A XOR | l07 → l11。MMA 固有片段排列和指令同版，读写地址必须互逆。 |
| 异步拷贝、缓存策略、L2 提示、分组 | l12 → l17。首次异步拷贝带最小提交、等待和 CTA 屏障，否则跨线程读取可能早于写入完成。额外用 [l13x](reports/l13x_commit.md) 测每 K16 提交，原版每 K32 一组。 |
| 双槽、预取、三槽、等待深度、展开、寄存器流水 | l17a → l23。稳态等待一组仍在途，尾部排空。K32 内及跨 K32 的 A、B 预取分别验证。 |
| 蛇形 MMA、2048 列条带、shuffle、128 位写回、寄存器复用、搬运顺序 | l24 → l29。单独收集时仍用 32 位写，再切换宽写回。 |

### Humming 原版还原实验

这里列的是[实验目录](humming/experiments/)的覆盖关系。性能主线未继承此处的 TMA、专职搬运组和其他已分流项。

锁定 [2c3631b](https://github.com/vllm-project/humming/tree/2c3631b780f7ae76fccf8f615a392963a483c0dc)。**上游 Python 入口限制 B 至多 8 位**。[此前的 JIT 对照](legacy/docs/SM90/README.md) 在实验副本放开 A/B 同为 FP16 的断言并加入行号信息，随机 3.9434 ms。它是另一批次的分发参照，未参与本轮配对判定。这次直接用 nvcc 编译提取的 kernel 和模板实参，保留该提交的 Humming C++ 头文件依赖。每个程序有自己的 main、输入、参考、校验与计时，无需 Python JIT 或其他 demo。

[默认还原终点](humming/experiments/h12_stream.cu) 与该 JIT 记录的 85 个配置宏一致。固定 dense、FP16 累加、无 bias、单位通道尺度、每块 K32。上游的稀疏、MoE、量化、UMMA、FP8 K 批处理及多播分支在此配置未启用。只覆盖该特化，不推断任意尺寸或其他 GPU。

| 上游实际执行的路径 | 独立实验 |
|---|---|
| B 预排、写回与主循环复用共享空间、两级到三级、消费端展开、B 指针步进 | g00 → h00。起点沿用 Humming MMA 接口与异步搬运。物理 B 从 N×K 改成 K/8×N×8，预排和读取必须同时匹配。 |
| 常驻网格、CTA 64×256、warp 64×64、四 warp 共同发射 WGMMA、B 列置换 | h01 → h04。SS 读描述符、发射和等待及输出片段必须配套。B 置换同时逆映射输出和尺度。[x04](reports/x04_grid78.md) 只减常驻 CTA 数，[x05](reports/x05_bounds.md) 单测编译时最小块数提示。 |
| mbarrier、TMA A、A 预取、五维 B、通道尺度及其预取、三维 C | h04a → h08。事务字节和屏障配错会导致提前读取或等待不结束。默认专职搬运分支不预取 tensor map 描述符，数据预取为 A 和尺度，flat B 不触发。 |
| 生产与消费分工、生产端展开、24/232 寄存器预算、M 分组 36、尾波分 K、TMA reduce.add | h09 → h12。先建立生产和消费两组各 128 线程的空满协议，再改变预算。首段发布、后续累加和锁复位缺一会丢部分和或阻塞。 |
| 默认分支消融与方形调优 | [x01](reports/x01_plain_a.md) 单独取消 A 的 64 B swizzle，[x02](reports/x02_plain_c.md) 单独取消 C 的 128 B swizzle，[x03](reports/x03_early_scale.md) 只提前发射尺度载入。s00 → s04 从 h01 分出，固定 128×128、cp.async，依次隔离 SS、组内写回、列置换、Stream-K、分组 8 和拆分等待。 |

## 复测

在仓库根目录使用 CUDA 12.8、cuBLAS、CUDA Driver API 和支持 sm_90a 的 GPU。测量环境为 nvcc 12.8.93、驱动 580.105.08、NCU 2025.1.1。只跑单个程序可执行下列命令。

```bash
git submodule update --init third-party/humming
PROFILE=0 bash gemm/fp16/tools/run.sh leet gemm/fp16/leet/mainline/p06_mma.cu
PROFILE=0 bash gemm/fp16/tools/run.sh humming gemm/fp16/humming/mainline/m08_stream.cu
```

全量复测另需 NCU 性能计数器权限，以及 [KDA](https://github.com/NVlabs/kda/tree/9d6c4c122636ec980b62036b6236bee2ec9a26e2) 和 [策略库](https://github.com/InJuly7/kernel-opt-handbook/tree/72784638c9eedd9b92c36a3d7ea99c2e9a91f8a8) 对应的 [本地链接](../../third-party/)。将 NCU 的 extras/python 放在 PYTHONPATH 中。使用新的输出目录，避免复用旧采样。

```bash
export OUT="codex-output/fp16-$(date +%s)"
for track in leet leet_experiments humming experiments; do
    bash gemm/fp16/tools/run.sh "$track" || exit 1
    bash gemm/fp16/tools/analyze.sh "$track" || exit 1
done
python3 gemm/fp16/tools/report.py --out "$OUT"
```

- **正确性**　逻辑输入为行主序 A[M,K]、B[K,N]，输出 C[M,N]。种子为 `0x12345678` 和 `0x9abcdef0`。先用 NaN 填充 C，计时前后对 33,554,432 项逐项比对 cuBLAS FP32 累加。±1、±2 输入要求完全一致。均匀随机数在 [−0.5, 0.5) 生成后转 FP16，要求无非有限值且相对 L2 ≤ 0.02，实测最大 0.013206。Humming 还校验 65,536 个锁已清零。
- **独立计时**　每版每组输入预热 5 次，CUDA Event 测 7 批，每批 3 次。按正序、逆序、A/A 正序、A/A 逆序分别启动进程。不锁频，记录设备时钟，保留正常缓存。排除初始化、权重预排、描述符、参考和 profiler。吞吐用 2MNK 计算。
- **加速判定**　节时为 1 − 子版中位数 / 父版中位数。每种输入取父子两版 A/A 逆序与正序中位数比值偏离 1 的最大绝对值作噪声。两种输入各两轮均超过噪声才判稳定。该规则不提供统计置信区间。补测只使用同批的父子数据，已通过 [检查脚本](tools/check.py) 核对源文件哈希、策略和目标 launch。
- **NCU 与 KDA**　对均匀随机单独采样。过滤目标函数，跳过 5 次取第 6 次，full、kernel replay、base 时钟、每轮清缓存，见 [采集命令](tools/run.sh)。每版原始指标 2133 或 2134 项，KDA 有效 118/123。设备指标列表缺少 UTCHMMA、tensor memory、UTCMMA、ICC 和 GCC 指令请求相关的 5 项，未补零。NCU 全量采集另提示 6 个 CTC 收发派生项不可用。参见[计数器定义](reports/metrics.md)。PC 占比无法直接换算为节时。
- **证据**　本次计时、编译、SASS、NCU、KDA 和边判定保存在本地 `codex-output/fp16/{leet,leet_experiments,humming,experiments}`，补测在同级 `extra`、`last` 和 `paired`。该目录由 Git 忽略。逐版 Markdown 保留范围、配对原始批均值、A/A 中位数、噪声、热点、哈希和计数器。代码来源及许可见 [LeetCUDA](legacy/SM80/LICENSE) 和 [Humming](../../third-party/humming/LICENSE)。
