# 配对计时与复算

## 采集

- 先按实际服务或项目口径测. 无既定协议时, 同一物理卡, 同一驱动进程内交错运行基线和候选. 预热到稳定, 固定输入, 工作区和缓存策略, 记录时钟, 并发及异常. 把编译, 建图和分配移出稳态计时, 冷启动需求单列.
- 在同一流用 CUDA/HIP event 包住完整设备路径. 短调用用多次批均值, 等待结束再读时间. 多流先建立汇合依赖, 端到端则按真实同步边界测墙钟. 拆开的单段时间只辅助定位.
- 对耗时用同批的正序和逆序两次独立采集, 另测各版本的同版重复 A/A. 保留未舍入原始样本. 跨卡只比较各卡内部的配对收益. 若目标是吞吐, P99 或特定 SLA, 按目标另算, 下面的中位数工具仅用于辅助.
- 版本多时轮换库次序, 减少固定位置和前一个版本的影响. 临界收益换一批或换加载顺序. 噪声过高先查设备占用, 温度和路径漂移. 异常批有证据才剔除, 保留原记录并整批重测.

## 自带工具

两个 Python 3 脚本只用标准库. 在本仓库内运行下例, 或将 `SKILL` 设为本技能根目录. 输出文件放在本次实验目录. 已有合适的驱动和判定协议可直接沿用.

```bash
SKILL="$(git rev-parse --show-toplevel)/.agents/skills/kernel-tune"
python3 "$SKILL/scripts/schedule.py" base variantA variantB --cycles 2 > order.csv
python3 "$SKILL/scripts/compare.py" pair.json --target main
```

[schedule.py](../scripts/schedule.py) 仅生成顺序, 交给现有驱动执行. 每个方向每周期 2N 轮, 采用 Williams 轮换和镜像. 轮内两遍 arm 0 和 1 分别为正测与同版重复, 先后交替. 按 CSV 行顺序执行, 记录 `order,round,arm,slot,variant` 和耗时. 每个输入核对无重号, 漏项, 错序, 再按方向, 版本, arm 分组. 示例可分别比较 base->variantA, base->variantB.

[compare.py](../scripts/compare.py) 每次比较同批计时的一组基线和候选. JSON 中 `parent` 表示基线, `child` 表示候选. 下面是**模拟数据**, 正序和逆序均记录基线与候选各自的批均值和 A/A, 单位 us.

```json
{
  "parent": "base",
  "child": "variantA",
  "cases": {
    "main": {
      "rounds": [
        {"order":"forward","parent_ok":true,"child_ok":true,
         "parent_us":[100,101,100],"child_us":[96,97,96],
         "parent_aa_us":[100,100.1,101],"child_aa_us":[96,96.1,97]},
        {"order":"reverse","parent_ok":true,"child_ok":true,
         "parent_us":[101,100,100],"child_us":[97,96,96],
         "parent_aa_us":[100.1,101,100],"child_aa_us":[96.1,97,96]}
      ]
    }
  }
}
```

用 `--target` 和 `--guard` 重复列出预定必测项, 缺项报错. 其余输入自动作为保护组. 每组至少三个有效批均值, 同序样本数一致. 仅在实际校验成功后写入布尔值. 可直接读取本项目 FP16 的配对 JSON, 此时 rounds 按正, 逆存放, 用例级 `"aa":{"base":[100,100.1],"variantA":[96,96.1]}` 替代四个 `_aa_us` 数组, 分别代表每版独立两次 A/A 的中位数. 版本键取文件名去扩展名. 可选 `noise` 是比例小数, 需与复算值相符.

## 按场景复算

按[主线准入策略](mainline.md)事先划分场景. 建议按场景为每组基线和候选单独保存 JSON, 未标场景的文件仍按单场景处理. 两个场景基线不同时必须分文件.

若多个场景共用同一组基线和候选的计时文件, 为每条用例添加 `scenario` 字段. 例如 `cases.short_random` 和 `cases.short_tail` 标为 `"scenario": "short"`, `cases.long_random` 和 `cases.long_tail` 标为 `"scenario": "long"`. 每条主线单独运行一次.

```bash
python3 "$SKILL/scripts/compare.py" pair.json --scenario short --target short_random --guard short_tail
python3 "$SKILL/scripts/compare.py" pair.json --scenario long --target long_random --guard long_tail
```

含标签时必须指定场景, 所有用例都须有标签. 只对选中场景内的剩余用例自动应用保护组规则. 显式指定的主测或保护组不在该场景内时会报错.

## 判定边界

默认执行[主线准入策略](mainline.md)的计时检查. 每个输入, 每个版本单独测 A/A. 内嵌 A/A 时对同序同版的重复与正测中位数求比, 独立 A/A 时对同版的第二次与第一次中位数求比. 取各比值偏离 1 的最大绝对值. 保留原始精度, 核对声明的噪声.

输出每序时间, 节时, 平均节省 us, 等效加速比, 噪声和提速门槛. 主测看是否提速, 保护组只检查回退和波动. 正确性失败或格式缺失返回非零. 退出码 0 仅表示复算完成, 须读判定, 另核对来源, 实际环境, 路径, 必测清单和独立复测. 按真实频次汇总时, 先分别加权原始耗时再求比例, 仍列出最差组.

## 固定阈值复算

通用调优有指定固定阈值或需复现历史口径时, 显式传 `--min-pct P` (P 为百分数). 此模式用严格大于固定阈值的两序平均节时, 且两序均须超过噪声. 每序绝对变化和噪声都不超过阈值记阈内, 不能宣称等价. 固定阈值结果不能作为手册准入结论.

- 默认 `--regression direct` 按 `候选耗时 / 基线耗时 - 1` 算变慢幅度.
- 复现 TopK 历史交换对照时配合 `--regression swap`, 按 `1 - 基线耗时 / 候选耗时` 算换回基线的节时. 固定阈值模式下两种回退都要求各序幅度严格超过 A/A 且均值严格超过指定阈值. 先算每序, 不能把平均节时取负当交换结果.
