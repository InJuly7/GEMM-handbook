# 排除的采集记录

p1 至 p7 的旧 hipprof --hip-trace 任务虽各自导出了 78 个 kernel 事件，所有采集日志都记录了 signal 11。这里保留原始文件便于查验。表格、图和 KDA 分析只使用 ROCProfiler 硬件时间戳（本地）。独立 HIP event 计时和计数器来自另起的进程。

p7 在远端沿用了[旧采集脚本](original-profile.sh)，6 个额外的 HIP trace 进程同样异常，全部排除。用于 KDA 的时间戳先于这些进程独立采集。复测使用[去掉异常跟踪步骤的脚本](../../tools/profile.sh)。
