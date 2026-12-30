# 采集, 分析与收益排序

从 kernel-handbook 根目录运行. 查看 `third-party/kda/skills/kernel-profiling/SKILL.md` 计时和 NCU 章节, 遇到采集或命名差异查同目录 `reference/ncu.md` 与 `reference/metric-names.md`. 可用本地中文版本. 仅限 NVIDIA. HIP 结果不能当作 NCU 数据.

## 采集

已有报告可直接离线分析. 新采集时用真实输入, 优化构建与行号信息, 核对 kernel 名, 特化, grid, block 和启动序号. 先正常预热与计时, 再单独 profiling. 报告注明 GPU, 驱动, 工具链, 时钟, cache, replay 和版本. 记录预热轮数, 种子和启动过滤参数.

```sh
# NAME, SKIP, OUT, BIN 由实际 workload 确定, SKIP 为匹配的预热次数
mkdir -p "$OUT"
ncu --set full --import-source yes -k "regex:$NAME" -s "$SKIP" -c 1 \
  -o "$OUT/current.ncu-rep" "$BIN"
```

按实际程序追加参数. 若多阶段, 分别确认各 launch, 完整序列另行计时. 仅对相同范围, 输入, 数学语义与环境的版本算加速比. 更换硬件或工作负载时分开报告.

## KDA

让 ncu 位于 PATH, 或把 Nsight Compute 的 extras/python 加入 PYTHONPATH. 每次选择新输出目录. 脚本会调用 KDA 的 analyze_reports.py, 加 --hotspots 时再调 extract_stall_hotspots.py. 缺 PC 采样时先看汇总, 再补 SourceCounters. 若有多个 launch, 按实际 action 分开读, 禁止默认把第一条当目标.

```sh
python3 .agents/skills/kernel-report/scripts/analyze.py \
  --report "$OUT/current.ncu-rep" --tag current --out "$OUT/kda" --hotspots
```

对比时追加 `--report "$OUT/parent.ncu-rep" --tag parent`. 可加 `--kernel '函数名正则'`, 该过滤作用到每份报告. 保存原始 .ncu-rep 或 .ncu-repz, metrics_all, metrics_key, rules, coverage.json, 热点, 比较表和计时日志. 原始大文件默认存 codex-output/ 下.

coverage.json 按 KDA 当前 KEY_METRICS 和别名统计各 action. 有效零值保留, 派生零值再核对输入是否齐备. 缺项先用目标机器的 `ncu --query-metrics --query-metrics-mode all` 和版本文档辨别. 对可用缺项以相同筛选和参数追加 `--metrics 名称1,名称2` 到 full 采集命令, 换文件名并重新分析. 核实补采前后确为同一工作负载, 不跨启动拼接比率. 缺项单列硬件不支持, 工具版本差异, 权限或缺少可重跑程序等原因. 未核实的为 N/A (原因待查), 不能凭缺项推断硬件能力.

## 选择证据

每个假设先选 2–5 项关键证据写进正文，分组表按需扩展。用本版实测对照可比版本或由访问宽度、分工、峰值等推导的参考值，写清假设。没有可信参考值时给出可检验的变化方向。平均与总量、active 与 elapsed、全局与局部口径分开。

逐版报告区分两次比较。直接父版 → 本版解释已做的改动。本版 → 验证版检验下一步建议。若下一主线同时改了多个变量，优先找单项对照，标出其实际父版。只能做整体比较时，说明无法单独归因。指标改善与稳定加速分别判定，保留反例。

| 变化 | 直接证据 | 代价或反证 |
|---|---|---|
| 全局合并或向量化 | load/store 分开看 sectors / requests, 结合访问宽度, 活跃 lane, 动态 LD/ST | 指令减少不保证 DRAM 字节下降 |
| CTA 复用或线程分块 | global load 次数, 读取量, 发射效率 | 寄存器, local 访问, 同步 |
| SMEM padding / swizzle | excessive wavefronts, 冲突指令 PC | SMEM 用量, 地址计算 |
| 流水或 warp 分工 | 等待热点, eligible warps, tensor 忙碌度 | barrier, 资源占用, 角色差异 |
| 切分任务或尾波 | waves/SM, 各 SM active cycles 的离散程度 | 归约, 额外 launch 与完整序列耗时 |

用 PC 采样占比定位, 再结合源码或 SASS 检查依赖和发射空隙. 样本占比不是可消除的耗时. 报告保留单位和分母, 分母为零写 N/A. 正常计时加速比为父版耗时 / 当前耗时. 单版删去父版列, 仅有 NCU 时禁止拿 replay 的耗时替代独立 benchmark.

## 主线筛选

- 同批目标输入正序、逆序各算 `1 − median(子版耗时) / median(直接父版耗时)`，按未舍入的带符号均值筛选。闭区间 [−0.5%, +0.5%] 内和更大的回退默认列入实验。超过 +0.5% 仍需检查稳定性。所有必测输入每轮都超过各自 A/A 噪声才标稳定加速。
- 例外列出受益后继和反向消融链接。只关闭该项时，各输入两轮都变慢且幅度都超过 0.5% 和噪声，才能支持协同。必要依赖列出编译约束或正确性反例。上游采用、单个计数器改善都不能代替证据。
- 主线只连接相邻保留版。核对移除项没有通过源码、模板或产物回流，检查后继重新编译、校验、配对计时和采样的证据。缺失时保留原实验关系并标待复测，不能改挂父版或拼接旧数据。

## 方向排序

每项给出具体位置, 机制, 证据, 预计整核耗时降幅, 置信度及验证指标. 优先同负载消融数据, 其次是关键路径上的可消除时间或有依据的模型. 若可证明阶段独占整核时间比例 f, 预计其局部加速 s 倍且其余成本不变, 则整核耗时降幅约为 f * (1 - 1/s). 显式给出假设与新增开销. 避免把重叠阶段的时间重复计算.

NCU 的 global 估计仅作线索, local 估计缺少权重时不可直接比较. 无法量化时按有依据的高, 中, 低排序, 同档再按证据强度排序. 合并同一根因, 不累加候选收益, 不凑数. 未测建议最多六项，已记录的对照不受此限。没有可信建议时说明缺少的证据。
