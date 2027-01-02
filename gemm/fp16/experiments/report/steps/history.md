# 历史消融与编译限制

Humming 数据属于改写前的模板版. 提取公共驱动前的实现见[新计时与采样](../standalone/README.md).

编号按[原始顺序](../intermediate/README.md). 以下节时只用于原始配对. [现行路线和补测](README.md)另列.

## 搬运与访存

- **SIMT 合并访问** 原来的 [l02](../restore/l02_lanes.md) 只改变 B 和 C 的列归属. 原始 01 到 06 都按每 lane 连续 8 列计算. [q01](../controls/q01_lanes.md) 在启用 A/B 共享分块和向量搬运后再重排列, 平均节时 -0.162%. 07 起使用 MMA 指令规定的片段布局. 协作搬运中的连续 16 B 向量访问仍保留.
- **缓存和提交** [l13x 至 l17](../restore/README.md) 的每 K16 提交, 绕过 L1, 显式 L2 提示都未带入. 每个 K32 提交一次. 第一次使用异步搬运时必须提交, 等待完成再让 CTA 同步, 否则其他线程可能读到未完成的数据.
- **寄存器和写回** [l19a 至 l21](../restore/l19a_panels.md) 的手动展开和双套寄存器, 及 [l24 至 l29](../restore/l24_snake.md) 的蛇形调度, CTA 分条, 收集, 宽写, 寄存器复用, 改变搬运顺序都留在实验中. 第一批在循环内复用一套片段, 交替搬 A/B, 直接写 32 位.

## 流水与预取

| 步骤 | 原始直接基线节时 | 后续证据 |
|---|---:|---|
| [10](../intermediate/10_ld_b.md) B 转置矩阵加载 | -4.663% | 在第 13 版启用双路异步搬运后改回手动拼装, [q05](../controls/q05_no_ld_b.md) 慢 9.816%. 在第 16 版做相同消融, [q11](../controls/q11_scalar_b.md) 慢 8.558%.  |
| [14](../intermediate/14_slots.md) 第二块共享缓存 | -3.136% | 第 15 版在读当前块期间写下一块. 只有一个槽时, 两批线程会同时读写同一地址. 先单测容量代价, 再测重叠. 13 到 16 总耗时下降约 5.3%.  |
| [15](../intermediate/15_pingpong.md) 搬运与计算重叠 | +0.430% | 固定双槽和 A 首片先读, 只关闭提前搬运, [q06](../controls/q06_no_overlap.md) 从 6.0139 回到 6.5504 ms, 配对慢 8.931%.  |

初筛时 09 到 13 按四项整组重配. 12 在新输入上未过线, 仅作中间对照. 以下为原始单步观察. 先对 B 做异步搬运节时 2.784%, 之后 A 再节时 6.253%. 若先动 A, [q03](../controls/q03_async_a.md) 慢 1.547%. 双槽下只预取 A 首片节时 7.774%, 只预取 B 的 [q12](../controls/q12_only_b.md) 节时 4.252%. 相对 A 版再提前读 B 的 [q09](../controls/q09_next_b.md) 慢 0.154%, 且编译产物出现 `LTC128B`. 第 16 版只保留 A 首片预取.

[第三槽](../controls/q07_slots3.md) 慢 5.974%. [放宽等待](../controls/q08_wait1.md) 仅相对三槽节时 0.646%, 合计仍慢于双槽. 两槽时每轮只有一个未完成组, 若直接用 `wait_group 1`, 下一轮可能读取尚未写好的数据. 双槽版本一直等到 `wait_group 0`. 第 16 版再加 [CTA 分条](../controls/q10_stripe.md) 只节时 0.039%.

旧版 [l_ref](../restore/l_ref.md) 是上游特化, [l29](../restore/l29_copy_order.md) 是按原顺序还原的终点. 它们来自历史批次, 仅用于核对路径. 原始编号 01 到 13 与 q01 到 q04 同属 cleanL. 后半段在 finalL 以相同源码重跑 13, 与 14 到 16 及 q05 到 q12 配对. 表中耗时为两序合并中位数, 每步节时均按同批保留基线直接复算, 原始单步观察另列.

## 调度与分块

- **三级流水** 把第 24 版的阶段数单独降到 2, nvcc 命中 [context.cuh 第 99 行](https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/include/humming/utils/context.cuh#L99-L100) 的静态断言. 这是该 Humming 特化的限制. 保持 warp N64 只改回 128x128 也会命中下一行断言, 此时 N 方向仅有两个 warp. 两个负向编译日志分别在本地 `codex-output/clean16/dependency/{only_stages,square}.cu.log`.
- **常驻调度** [21](../intermediate/21_persistent.md) 在 MMA 下慢 0.439%. 到 WGMMA 后, [c01](../controls/c01_no_grid.md) 只改网格, 随机两轮分别慢 2.885% 和 3.193%, 都超过 0.399% 的 A/A 噪声. 整数两轮也都慢约 3%. 21 只作消融. 现行路线在 wgmma_wide 后单测常驻调度.
- **分块依赖的边界** [c02](../controls/c02_no_wide.md) 把 warp N 改回 32 后, [c03](../controls/c03_square.md) 可以正常跑方形 CTA. 两项单独变化都未稳定提速. 22 和 23 仅作对照. 24 与固定终点 25 分块相同, 用来单测 Stream-K. 方形启用同款 Stream-K 对 25 仅节时 0.63570%, 未过线.

## 其他对照

| 旧版 | 去向与检查 |
|---|---|
| g02, h00 | 不复用输出区, B 从固定基址按坐标读取. 第 25 版单独加回[共享复用](../controls/c04_reuse.md)和[滚动指针](../controls/c07_advance.md), 平均节时分别为 0.274% 和 0.049%.  |
| h04, h11 | 线性 B 列序, M 分组为 1. 终点加回[列置换](../controls/c08_permute.md)和[M 分组 36](../controls/c09_raster.md), 平均节时分别为 0.266% 和 0.249%.  |
| h04a, h05, h05a, h06, h07, h07a, h08 | 整组留作实验. mbarrier 和 TMA A 原来有回退, 其余小收益项也没有保留这条路径的必要. 主线沿用 cp.async 和普通写回, 没有 TMA 描述符构造, 数据预取或 TMA 写回调用.  |
| h09, h09a, h10, h12 | 不使用专职生产者, 生产端展开, 动态寄存器预算和 TMA 归约. 第 25 版只在第 24 版上新增 Stream-K 分工及必要的归约协议.  |

Humming 模板需要部分值为 false 或 0 的接口常量. 主线不包含上述实验实现和调用. [验收脚本](../../../tools/lineage.py) 检查父版连续性, 额外源码差异, 必要配置, SASS 和协同证据. 实验文件不会被主线 include.
