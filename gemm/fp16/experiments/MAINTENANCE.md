# FP16 实验维护

Codex 接手时, 先按[主线来源](MAINLINE.md)查已有实验, 再读对应的[主线报告](../mainline/report/README.md)和直接基线源码. 核对输入场景, NCU 信号和已有结论, 避免重做相同实验.

## 一次实验一条记录

1. 从当前主线做单项对照, 放在 `src/controls/<ID>.cu`. 从其他实验继续时, 保留原主线来源. 组合实验写清各项改动和消融 ID, 和同一主线单独配对后再决定是否入选.
2. 同步[覆盖清单](../tools/coverage.json)与文件头. 沿用基线所在批次 (`leet` 或 `humming`), 新增唯一 ID 和 `point`, 保留已测版本. 新策略同步相应的代码差异校验, 不跳过旧检查.
3. 登记时必须建同名记录 `report/controls/<ID>.md`, 还原实验用 `report/restore/<ID>.md`. 可链接本轮记录. 未测时标题写 `# <ID> 待测`, 正文写假设. 按[复测方法](../README.md#复测)验证后更新标题, 记录结果, 去向, 重试条件和证据路径. 产物放到主工作区独立的 `codex-output/<任务>/`, 不覆盖旧采样.
4. 在仓库根目录执行下方检查. 若改变维护方式, 同步本页和索引生成器.

## 公共驱动

常规程序在 GEMM 上方写明 A/B/C 的 shape、dtype、默认 M/N/K、CTA 和 warp 分工及实际启动示例. 在文件顶部按相对路径引入 [benchmark.hpp](../benchmark.hpp), 底部保留自己的 `main`. 参考 [grid_312](../mainline/grid_312.cu), 在传给 `benchmark` 的 Lambda 里写清 grid、block、动态共享内存和实参. 不用宏隐藏启动.

预排 B 的版本还要引入 [packed.hpp](../packed.hpp). 参考 [mma_prepacked](src/intermediate/mma_prepacked.cu) 给工作区做值初始化, 按需选择布局和 TMA 描述符. Lambda 按引用捕获同一个工作区, 初始化和分配放在计时外. 旧版协作启动用 [cooperative.hpp](src/legacy/cooperative.hpp), 在各自的 main 里组装参数并调用 `cudaLaunchCooperativeKernel`.

单独复现用 [materialize.py](../tools/materialize.py) 导出源码及依赖. 新采集记录所有依赖头的哈希. [迁移清单](../tools/driver_manifest.json)绑定历史采样与当前 Lambda 实现, 不要改写历史样本以适配新实现.

Humming 来源的 54 份程序除本地公共驱动外只用 CUDA SDK 与标准库. GEMM 入口名统一为 `gemm_fp16_` 加源码文件名去掉 `.cu`，定义、启动、动态共享内存设置和 NCU 过滤器使用同一名称。使用现有大写 PTX 宏名. 改动时核对[源码和 SASS](../tools/standalone.py), 先用独立 OUT 采集. 目标指令改变需重测计时、复测及 KDA, 不沿用[旧指纹](report/standalone/README.md). 新实验待测时保留同名记录, 不向已签名的采样表填入占位数值.

## 文件头

第二行保留测量 ID, 第三行保留上游来源. 例如 [q08_wait1](src/controls/q08_wait1.cu) 的第二行如下.

```cpp
// q08_wait1 | mainline=16_next_a | baseline=q07_slots3 | direction=async-granularity | change=三级缓冲中放宽到 wait_group 1, 尾段仍排空
```

| 字段 | 填写规则 |
|---|---|
| `mainline` | 沿 `parent` 回溯到的来源标识. 历史版取清单的 `capture`, 新版取语义文件名去掉 `.cu`. 没有对应主线填 `-`. |
| `baseline` | 直接比较的测量 ID, 与清单的 `parent` 一致. 独立起点或外部参照填 `-`. |
| `direction` | 与清单的 `strategy` 一致. |
| `change` | 写清哪里发生了什么变化. 结果和速度写在实验记录中. |

例如 [c03_square](src/controls/c03_square.cu) 来自 [wgmma_persistent (历史 24_wgmma_ss)](src/intermediate/wgmma_persistent.cu), 实测对照是 [c02_no_wide](src/controls/c02_no_wide.cu). 不能把这次收益直接归给主线.

## 归档中间版

[原始顺序](report/intermediate/README.md)串联 25 版. 移出的版本按原文件名放在 `src/intermediate/` 和 `report/intermediate/`. 为保留采样哈希, 源码头沿用原始四段 "ID | 直接基线 | 方向 | 改动", 不改写为新对照格式. 旧 controls 的 `mainline` 保留当时来源, 可指向中间版.

[清单](../tools/coverage.json)的 `parent` 只记原始单步, `group` 标记 mainline 或 intermediate. 历史配对使用 `ORIGINAL_BASE`, `capture` 只用于追溯原名和复测表. [现行路线](../tools/route.json)另记批次, 上一保留版和可独立改变的变量. 新加入主线的分步实现与旧四批分开采集. 其消融补丁, 基线和计数见[分步核验](report/steps/README.md).

现行 16 版只从 thread_tile_4x8 起算. `batch` 不能重置基线, 不允许性能准入例外. 所有非起点都要有相邻的同批初测、换输入重编译复测及两轮保护组, 缺测或未过线立即拒绝发布. m00_base 的原始 parent 为 `-`, [对 next_a 的失败实验](report/mainline/mma_prepacked.md)独立归档. 新分支的[重选补丁与数据](report/reselection/README.md)按批次查找, 不改写旧采样. `original_group` 保留历史初筛分组.

改主线时同时更新路线, 差分说明和复测证据. 用 `python3 -B gemm/fp16/tools/audit_route.py` 核对手册与源码, 同技术在 A/B 分开计, 每个优化步限一个单项或两至三个协同项. 只有重新核实原始数据后才更新对应的 `FRESH_SHA` , `step_trials.SIGNATURE` 或 `reselection.SIGNATURE`. 用 [report.py](../tools/report.py) 重建全部页面并核对 123 项. 不手改自动生成页.

## 独立历史

- `src/restore/` 按 `leet_experiments` 和 `experiments` 两条还原链查找. 清单的 `origin` 表示上游对应实现, 不能反推主线来源.
- `src/legacy/` 保留原路径和采样 ID. `shared` 和 `standalone` 各自在本组解析基线, `change` 单独占第三行. `dispatch/flat_weight.hpp` 中三个配置按 [BRIDGE](../tools/legacy/SM90/variants.py) 分别标注. 公共驱动, 输入初始化 `fill`, 库调用及分发包装不算实验 GEMM.

## 校验

```sh
python3 -B gemm/fp16/tools/experiment_metadata.py --write
python3 -B gemm/fp16/tools/experiment_metadata.py
python3 -B -m unittest discover -s gemm/fp16/tools
```

`--write` 只更新 `MAINLINE.md`. 日常检查省略该参数. 待测项只做登记检查, 批次采集完整后再运行 `check.py` 和 `report.py`.

文件头变更会改变源码 SHA-256, 要在副本中用原日志复算并同步报告里的当前源码摘要, 保留采样摘要和代码行号. 计算代码有变动时使用新 ID 重新测量.
