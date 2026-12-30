# TopK v2 联合调优进展

**复测优先级**　通用输入先看 [cq1](src/cq1.cu)，高溢出且分数集中时看 [cv4](../topk-v2-select/staging/src/cv4.cu)，混合分数另看 [cx3](../topk-v2-select/staging/src/cx3.cu)。后两版的性能数据来自卡 6，卡 4 正独立复核。

S3 上的 BW1102、gfx938、72 CU，独立 HIP 合成输入。完整调用含清队列、选择和修复。KDA 分段用独立采集的时间戳，硬件计数另采。仅在同卡同批比较，尚未测 SGLang 端到端吞吐。没有改动线上内核。

| 重点 | 已核实的结果 | 当前限制 |
|---|---|---|
| 通用输入 | 卡 4 的 [cq1 对 ck5](round89.md) 在 11 组中 5 组提速、6 组未分出。C 为 400.21 μs，H 为 397.60 μs | 依赖同一流、每行一个修复块、1024 线程和首次写回前同步 |
| 高溢出 | 卡 6 的 [cv4](../topk-v2-select/staging/proof/README.md) 直接在选择时验证同分排名。高分不足且其余低分相同时，e/f/g 比 cu0 节时 37.9% 至 39.9% | 低分分散时可能重复扫描。卡 6 的 [混合组](../topk-v2-select/staging/widened/README.md) 仅提前完成 77/192 行 |
| 混合分数 | 卡 6 的 [cx3](../topk-v2-select/staging/moving/README.md) 在六组风险输入均提前完成 192/192 行。混合组比 cw5 节时 20.66% | 相对 cw4 的 C 收益换序后未确认 |
| 长行近邻 | 卡 4 的 [bw2](sharedrank.md) 在 D、J 分别为 727.44、721.41 μs | 选择阶段额外计数，其他分布会回退 |
| 空队列 | [机器码核验](place-code.md) 与[卡 6 复测](../topk-v2-select/staging/place/README.md)排除了把一次轮换的提升直接归因给四项写回 | 同一改动需要检查加载顺序、对应入口地址和 A/A 偏差 |

交互看板（本地） · [KDA 瓶颈](bottleneck.md) · [卡 4 完整报告](README.md) · [卡 6 复核记录](../topk-v2-select/STATUS.md) · [独立复测脚本](tools/quick.sh)
