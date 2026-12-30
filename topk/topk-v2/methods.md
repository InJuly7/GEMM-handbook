# 复测与指标定义

[结论](README.md) · [原版与实验](coverage.md) · [逐版报告](reports/route.md) · [独立验收](acceptance/README.md)

## 环境和输入

2026-12-29，S3 的原测试容器。计时与指标在设备 6，原生 JIT 验证在设备 3。BW1102，gfx938，72 CU，wave64，DTK 26.04.1，DCC 25.10.0-0，Clang 17，驱动 6.4.3-V2.1.2。未改锁频，MCLK 875 MHz，final 计时进程期间 32 个快照有 28 个 1300 MHz、4 个 600 MHz，覆盖 CPU 准备，不能精确归到一次启动。环境（本地） · 空闲检查（本地） · 正序时钟（本地） · 逆序时钟（本地）

输入为确定性合成数据。行号 r 从 0 开始，分数 FP32，行跨度为 W+4 个元素，有效长度 W−r，输出偏移 7r。除 C 起点固定 3 外，其他输入起点为 r mod 4。有效窗口外填正无穷以暴露越界选取。分数没有 GEMM 累加。输出连续 int32，每行 K=2048。构造、参考、计时均包含在[每份 .cu](trial/q09.cu) 内。

| 代号 | 行数 × W | 内容和目的 |
|---|---|---|
| C | 856 × 131072 | 唯一筛选输入。前 850 行以 −1 填充，前 8192 个分数为 −1 + ((37i) mod 3073) × 2⁻²⁴，末位 +∞，最后 6 行前 2048 项为 1。复刻上游集中溢出用例 |
| H | 856 × 131072 | 与 C 同一公式，改变起点分布，把前 850 行的 +∞ 移至倒数第二位，使首尾命中同一粗桶。机制由 H 内配对检验 |
| Z | 856 × 131072 | 前 850 行仅最后一项为 1，其余为 0。全键修复，低下标同分裁剪。最后 6 行与 C 同样构造 |
| L | 144 × 819200 | 类似 C，全部 144 行溢出。跨 131072 个位置的窗口。行数也不同，不用 C/L 相除推算长度扩展 |
| F、S、M | 856 × 131072、32768、65536 | 恰有 2048 项为 1，按 floor(i × (length−1) / 2047) 分散，含末位，其余为 −1。无溢出，用于四、单、双字快路 |
| R、T、P | 856 × 8188、16380、131072 | R、T 与 F 相同分布，分别触发 Register2、Register4。P 把胜者移至首 2048 项以验证快路提前退出 |
| B | 48 行，最大 262144 | 不计时。零长、K 两侧、分发和位图边界，NaN、±∞、±0、小值及重复键。另有独立 NumPy 对照 |

CPU 参考利用已知分布直接生成胜者集合，C/H/L 对扰动区独立稳定排序后加上必选列，B 对整行稳定排序。每个进程逐项检查输出、前后各 16 个哨兵和启动错误。计时场景另查溢出总数、前 min(容量, 总数) 项无重复且行号正确、剩余槽位未写。队列容量为 72 的版本在 C 走行标记扫描。B 和更多随机、极值输入见[独立参考](acceptance/check_outputs.py)。

## 如何读时间

[构建和执行](tools/test.sh) 将每个单文件编成独立 .so，并用首个源码另建计时驱动。每个库用独立 launch，输入和地址相同，默认流，缓存不主动刷新。驱动先逐版校验及预热 5 次。一个 HIP event 区间内连续 3 次清计数、选择、修复，取每次 μs。分配、CPU 参考、JIT、上下游和 profiler 均不计入。

正序、逆序各一个新进程。每轮同序两遍，轮换 A/A′ 标记。C 各 13 轮，其他各 9 轮。时间与 P10–P90 来自两序 A 样本，分位数线性插值。筛选先对每序算 1 − median(A 子) / median(A 父)，再平均两个未舍入降幅。噪声取父子两序共四个 |median(A′)/median(A) − 1| 的最大值。稳定性要求两序节时都超过该值。±0.5% 含边界和更大的回退都移到实验，主线没有例外。A/A 反映本批重复性，不提供置信区间。

每个 C 进程还在计时后执行 9 轮分段事件，起点位于清计数之后，中间插入额外事件。分段中位数不要求相加等于总时间。总表中的千行/s = 856000 / 总 μs。机器复核见 check_step 输入（本地） 和 检查结果（本地）。

| 批次 | 输入 | 用途 |
|---|---|---|
| series（本地） | C | 44 版，原版还原、首轮剪裁、父版消融 |
| clean（本地） | C | 22 版，分离四项分工、提示、网格与队列 |
| final（本地） | C | 27 版，重建后 10 版主线与反向验证，含 r00 和 r22 |
| lds（本地） | C | 5 版，粗直方图的宽读、清零和强制标量 |
| stress（本地）、emit（本地）、path（本地） | HZL、FSM、RTP | 首轮分支验证，三组各 9、7、5 版 |
| contrast（本地）、ties（本地） | HZFL、Z | 11 版跨分布复核，另用 4 版隔离同分位图 |

## 计数器

沿用 [MQA logits 的事件模型](../../mqa-logits/tools/diagnostics.py)。hipprof 的 pmc、pmc-read、pmc-write 各跑一次校验调用。每版两个目标，按校验日志中的库顺序、符号、Index、grid、1024 线程、wave64、LDS 和 scratch 核验。不同库导出同名 kernel，不能按名字聚合。共 209 组 × 2 阶段 × 3 遍 = **1,254 条**。每项取对应遍的原值，重复事件用首遍。无溢出时修复照常启动，VALU 为 0 合理。采样只用于归因，不用 replay 耗时判定。

| 指标 | 口径与限制 |
|---|---|
| SQ_INSTS_VALU、SQ_INSTS_VMEM_RD / WR、SQ_INSTS_LDS | 每次目标的动态指令总计，读写分开，不能等同字节。SQ_LDS_BANK_CONFLICT 与 SQ_WAIT_INST_LDS 保留原始事件值 |
| L2、外部流量 | 32 实例的 ΣHIT / (ΣHIT + ΣMISS)。EA 与 EA1 两端口读字节估算为 64 × RDREQ − 32 × RDREQ_32B，写估算为 32 × (WRREQ + WRREQ_64B)，再除 2²⁰。取自各自专项，受缓存状态影响 |
| 资源和静态指令 | hipFuncGetAttributes 给出 VGPR、共享和私有字节，hipOccupancyMaxActiveBlocksPerMultiprocessor 给出驻留上限。设备汇编按函数统计，涵盖未执行分支。z_rank 修复含 Folded Spill，其余样本 scratch 为 0 |
| rocprof 增补 | final 两遍 108 条（本地），覆盖 SQ_WAVES、分支、SALU、SMEM、VM、LGKM 和屏障等待。rocprof 报 HSA Node 8，对应第七张卡，见设备枚举（本地）。LDS 向上对齐到 512 B。等待总量受 wave 数影响，既非独占时间也不能相加 |

KDA 的 NCU 接口面向 NVIDIA。这里用海光 DTK 的原始事件、静态汇编和设备事件，未获得逐 PC 等待分布、实际动态驻留率或逐指令显存带宽。

## 复测命令

在本章目录执行。离线分析复用相邻章节 MQA 的指标定义、项目已有的 check_step.py 和 third-party/kernel-opt-handbook。仅做独立核验可直接运行 acceptance/audit.py。G 和 L 分别指向含目标 Git 对象的 SGLang 和 LightOp 仓库。

```bash
python3 -B tools/report.py
python3 -B acceptance/audit.py "$G"
# 可选，按上游重新生成所有单文件
G="$G" python3 -B tools/generate.py
```

在同版本测试容器内选空闲 gfx938。将本章的 tools、mainline、trial、restore、controls 放到全新目录。下列脚本按记录固定使用设备 6，空闲检查未通过会等待或退出。每个批次独立日志，不要在旧目录重跑。

```bash
bash tools/replay.sh
```

series、stress、emit 和 path 在工作目录，clean 在 extra，final、contrast、ties 和 waits 在 audit，lds 在 ldsrun。将同名日志目录复制到新证据目录，跳过 rocprof 的 tmp。构建日志保留 DTK 对 void 函数等的编译警告。原实验中曾因新增库通配符和显存延迟释放中断采集，正式批次按固定清单重新跑完。原始失败批次未计入。

原生 JIT 使用独立目录。先从本地 Git 对象导出完整 LightOp 及指定 SGLang Python 源码，再把目录和本章 tools 放入容器。在空闲设备上构建并运行。原始 LightOp 文件清单（本地）、构建日志（本地）、源文件验证（本地）、模块与 JIT 哈希（本地） 和 master 核对（本地） 可逐项追溯。

```bash
mkdir lightop sg
git -C "$L" archive 79a88d22497f47226f1ef07f1ffc7404cd3a3854 | tar xf - -C lightop
git -C "$G" archive 236bc3a6ced0abc3bb79f025cdd46e0946796759 python/sglang test/srt/test_topk_v2.py | tar xf - -C sg
(cd lightop && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) >lightop.sha
source /opt/dtk/env.sh
(cd lightop && HIP_VISIBLE_DEVICES=3 PYTORCH_ROCM_ARCH=gfx938 MAX_JOBS=24 python setup.py build_ext --inplace) >lightop.log 2>&1
DEVICE=3 bash tools/upstream.sh
```
