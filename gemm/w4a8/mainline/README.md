# W4A8 / mixed

[主线优化路线](report/README.md) / [输入与复现](../README.md)

| Kernel / 报告 | 基线 | 加速比 |
|---|---|---:|
| [mma](mma.cu) / [报告](report/mma.md) | 起点 | - |
| [rs](rs.cu) / [报告](report/rs.md) | mma | 1.70478x |
| [rs_async](rs_async.cu) / [报告](report/rs_async.md) | rs | 1.15005x |
| [async_copy](async_copy.cu) / [报告](report/async_copy.md) | rs_async | 1.07294x |
| [bits](bits.cu) / [报告](report/bits.md) | async_copy | 1.04755x |
| [table](table.cu) / [报告](report/table.md) | bits | 1.64545x |
| [prmt](prmt.cu) / [报告](report/prmt.md) | table | 1.49538x |
| [ws](ws.cu) / [报告](report/ws.md) | prmt | 1.08991x |
