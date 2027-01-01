# FP16 实验

[16 版主线](../mainline/README.md)从 thread_tile_4x8 连续比较. [next_a 重选](report/reselection/README.md)记录单项、组合、可重建补丁与原预排分支的对照. [mma_prepacked](report/intermediate/mma_prepacked.md)回退, 与其后四版一起归档.

**[按主线查实验](MAINLINE.md)** | [主线配对记录与复算](report/mainline/README.md) | [Codex 维护约定](MAINTENANCE.md) | [主线报告](../mainline/report/README.md) | [复测方法](../README.md#复测)

从主线报告出发, 在索引中找同一版的分支. 需要复算收益时, 沿实验文件头的 `baseline` 找直接基线. 独立还原和历史实验按下表查找.

| 实验类型 | 源码 | 报告 |
|---|---|---|
| 分步核验 | [新增源码及消融补丁](report/steps/README.md) | [配对计时与 KDA](report/steps/measurements.json) |
| 归档中间版 | [15 个归档实验](src/intermediate/) | [25 版原始顺序与筛选](report/intermediate/README.md) / [独立复测](report/mainline/validation.md) |
| 主线派生 | [实验源码](src/controls/) | [与直接基线的配对结果](report/controls/README.md) |
| 原版还原 | [70 个版本](src/restore/) | [逐步还原与分支实验](report/restore/README.md) |
| 历史实现 | [共用测试驱动](src/legacy/shared/) · [独立程序](src/legacy/standalone/) · [框架分发](src/legacy/dispatch/) | [18 份历史报告](report/legacy/reports.md) · [配置实验](report/legacy/dispatch/README.md) |
