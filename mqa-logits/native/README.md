# native 的实测与复核

[独立报告](../reports/native.md) · [独立 demo](../demos/native.cpp) · [前后版本同批对照](../screening.md) · [短序列](../short.md)

## 看哪一批

两机均在已授权的 `原测试` 内使用 gfx938 的设备 3，DTK 26.04.1。检查每个独立进程前的 8 张卡，显存和使用率均显示为零才启动。检查有时间间隔，不能排除进程内干扰。S4 与 S6 的 `bench.cpp` 哈希一致，二进制哈希不同，各批只对照本机。计时不启用 profiler。

| 目录 | 内容 | 覆盖和用途 |
|---|---|---|
| S4-build（本地） | BW1102，72 CU | 编译与 ISA。编译后的空闲检查未过，不作性能样本 |
| S4-clean（本地） | 双序（本地） · 门槛（本地） · 逐遍（本地） · 每实现（本地） | 主批。8 个进程，4464 个 TIME 样本。三遍 hipprof 均完整。短零前缀在 math 后触发停采，具体覆盖见报告 |
| S6（本地） | BW1101，64 CU，首批分序（本地） | 长随机双序及长零前缀正序，1674 个 TIME 样本。下次检查未过，不补拼逆序 |
| [S6-clean](S6-clean/) | [计数专用脚本](S6-clean/first.sh) · 逐遍（本地） · 每实现（本地） | 12 遍 hipprof 与 6 遍 rocprof，共 162 个目标 launch。长随机五组和长零前缀 math 完成后停采 |
| [S6-paired](S6-paired/) | [独立复测脚本](S6-paired/timing.sh) · 双序（本地） · 门槛（本地） | 同一 S6 构建，先短后长、先逆后正、先零前缀。8 个进程，4464 个 TIME 样本，不复用首批样本 |

`raw/env.log` 保存编译环境与输入哈希，`raw/build.log` 保存编译输出。`raw/bench.s.gz` 是同参数编译的设备汇编。首次构建后各独立目录沿用该机原二进制和这三份文件。`*.clock` 为采样快照，`idle.log` 为每次检查。原始计时日志位于 `raw/{forward,reverse}-页数-模式.log`，模式 0 全随机，1 零前缀。独立版的 5×20 次结果只作冒烟测试。`raw/pmc*/metrics.csv` 来自 hipprof，`verified/*/{input.txt,out.csv}` 来自 rocprof，各遍均保留 run.log。未归档工具临时库或可执行文件。

## 离线自检

在 Handbook 的 `mqa-logits/` 下执行，无需 HCU。Python 需启用断言。首条分析命令只允许 256 页零前缀的 rocprof 缺组，严格检查其余数据。其余批次独立读取。

```bash
python3 -B native/analyze.py native/S4-clean --partial
python3 -B native/partial.py native/S6
python3 -B native/analyze.py native/S6-paired --timing-only
python3 -B native/test_native.py
python3 -B native/tables.py --check
```

[生成基准](build.py)复用 v12 的输入、[原基准](../tools/build.py)和[校验与计时](../tools/measure.inc)。日志的局部编号 1–10 依次是 v1、v2、N3P128、v3、v4、v12、N3P256、N2P128、N3P64、N2P32。v1 只校验。每个进程逐条验证 10 条 CHECK 和 31 × 2 × 9 条 TIME，包括正逆顺序、轮次、A/A′ 交替和 32 次调用。有效 TFLOP/s 只计有效 token 的点积，分子为 `(1920 × 页数 − 1815) × 8192`。未清零的稀疏输出仅在 mask 置位时读取。

[分析脚本](analyze.py)按目标符号及模板实例核对 ISA（本地） 和分支来源（本地）。`mqa08` 与 `mqa10` 同时含 standalone 使用的三行函数和被测双行函数，必须匹配 `ILi6ELi2E`，静态 MMAC 为 64。三行则匹配 `ILi6ELi3E` 和 96。两种 profiler 各自检查符号、设备、索引、线程数、LDS、scratch 和可预测动态计数。每遍都有波数或可预测指令校验。重复事件保留在 passes.csv，pmc.csv 按首次出现去重，TCP 的 _sum 与对应基础名只计一次。58 项目录（本地）不含资源、静态 ISA 或派生比率。

原生实现的波数为 4B，B 为总 CTA 数。令 r 为每组行数，R 为行页数，N = R/r，E = ((−页数) mod 4) × (30/r)。每 CTA 初始化读 `a = 4r + ceil(r/2)`，总读 `aB + 13N`，LDS 指令 `(a + 32r)B + (8 + 8r)N`。两种形状均只有末页第一块写分数，令 U 为非空行页数，向量写为 `4R + 4U − 90`。三行的冲突与动态分支拟合见报告。脚本也核对双行等配置下的 SALU、VALU、SMEM。固定项由同形状 P 差分求出，页项和尾项使用两个长度拟合。它们是本次构建和输入的回归检查，独立机器可交叉验证，未证明按 PC 的因果关系。

## 在空闲 HCU 重跑

以下命令从 `mqa-logits/` 执行，需要容器内能读取该目录。使用新临时目录，保留原始归档。脚本固定设备 3、八卡空闲检查及 gfx938 编译选项。若检查未过就退出。复用原构建需确认源码、设备与环境均未变化，残缺目录先隔离检查。

```bash
run=$(mktemp -d /tmp/mqa-native.XXXXXXXX)
mkdir -p "$run"/{demos,native,tools}
cp demos/{native,v1,v2,v3,v4,v12}.cpp "$run/demos/"
cp native/{build.py,collect.sh} "$run/native/"
cp tools/{build.py,measure.inc,extra.sh} "$run/tools/"
(cd "$run" && bash native/collect.sh)
python3 -B native/analyze.py "$run"
```

完整采样每种形状和输入有 9 × 8 条记录，共 288 条。hipprof 使用 pmc、pmc-read、pmc-write 和 pmc-type 3。rocprof 沿用[五组事件](../tools/extra.sh)，只把 CSV 行数检查改为 9 个目标加表头。预热使用不含 mqa 的独立符号。核对命令和计数时区分 HIP device 3 与 rocprof agent 5。若换机器，先核实映射。

## 原版来源与历史证据

旧文件树可选。现存 reference.hpp 与历史 manifest 的字节哈希不同。[源码审计](source.py)使用 clean.hip 和生成器恢复当时两份头文件，再核对清单与 demo 函数，结果见 source.log（本地）。历史 mqa-130 与 mqa-multistage 的三行 P128 是本文的原版口径。当前 LightOp 的 `paged_mqa_logits_grouped_sparse.cu` 和 `paged_mqa_logits_grouped_native_fp8_impl.hpp` 中，group6 进入 native 分支、未设置行数且 persistent 参数为 0 时使用双行和最多 32 个 CTA。N2P32 单列。

```bash
old="${LIGHTOP_ROOT:?请设置 LightOp 仓库目录}/codex-output"
python3 -B native/source.py "$old/mqa-six-versions" | diff - native/source.log
python3 -B native/history.py "$old"
```

历史 Graph 含清 mask 的逐样本记录（本地）、源文件哈希（本地）、旧汇编（本地）与六阶段原始日志（本地）仅用于回看。三类输入、计时边界和设备分别说明，不能与本次 eager 样本合并。
