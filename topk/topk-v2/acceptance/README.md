# TopK V2 独立验收

**76 个单文件程序和 76 份报告通过逐版核对。** [主线](../reports/route.md)是 p00–p05 接 q06–q09，共 10 版。另有 23 个原版还原版本和 43 个实验。p06、p07 保留在最初编译的目录，读主线时从 p05 转到 [q06](../reports/q06.md)。

验收范围为 [236bc3a6](https://github.com/maxiaobetter/sglang-das/commit/236bc3a6ced0abc3bb79f025cdd46e0946796759) 在 gfx938 上的 HCU ragged FP32、精确 Top2048，主测 C 有 856 行、850 行溢出。仅在 C 上判定主线，其他输入各自比较。

**默认开关实测**　S3 设备 4 使用 SGL_KERNEL、RAGGED、有偏移且不强制拆开执行。未设置 SGLANG_DSA_FUSE_TOPK、旧别名或 SGLANG_OPT_USE_TOPK_V2。[直接调用后端](check_dispatch.py)时两个开关均为 True。Profiler 记录（本地）确认选择和修复各启动一次，850 个溢出行及 1,753,088 个输出索引全部正确。该结论限于上述入口和输入。

| 核对项 | 结果与证据 |
|---|---|
| 独立运行 | 76 个源码和可执行文件的摘要（本地）。S3 的 BW1102，上机测试与计时分卡。每次只复制一个 .cu 到独立目录，hipcc 构建，执行 B 边界校验和 C 校验、计时，全部成功。 |
| 独立参考 | [NumPy 稳定排序](check_outputs.py)按分数降序取前 K，同分保留低索引，再按索引升序输出。每版额外对照 520 行、1,064,960 个索引，零差异。核对空行、并列路径分界、正负半精度中点、NaN、无穷、跨窗、空起点指针、偏移上限、输入原样、队列及两端哨兵。共享库哈希与性能批次逐个匹配，见 series（本地）、clean（本地）、final（本地）、lds（本地）。 |
| 主线筛选 | 原始样本（本地）共 74 组直接父子，34 组在 C 两序均超过 A/A。9 个主线步骤同时满足该条件且平均节时严格大于 0.5%。最小为 [q08](../reports/q08.md) 的 +0.759%。[z_unroll](../reports/z_unroll.md) +0.371% 与 [z_ballot](../reports/z_ballot.md) −1.140% 均保留在实验。[同分密集的 Z](../reports/z_ballot.md) 上，z_ballot 反而节时 24.282%。 |
| 原版还原 | 从父提交 9a0f4fa2 到 [r22](../restore/r22.cu)，分别对照两端的 topk_impl.cuh、ragged 和 repair 入口及 launch。终点截取的 topk_impl.cuh 主体与上游逐字节相同，两段 kernel 忽略注释和空白后相同。JIT 的依赖和宿主封装单独验证，上游 12 项测试（本地）全过。 |
| 原始证据 | [独立复算脚本](audit.py)核对 9,092 个计时样本、1,254 条 hipprof 和 108 条 rocprof 记录。用正逆序各自的中位数算带符号降幅后取均值。性能数据未使用 profiler 耗时。 |

## 查到的关键差异

- 第一批 q07 关闭 ballot 时误删严格胜者写入，影响 11 个派生版。独立复现旧文件（摘要前缀 8dfe24f8）首项为 2886，应为 63。修复后重新验证 [q07](../trial/q07.cu#L640) 和全部派生版。验收仅使用修复后的产物。
- 传递提示和消费提示分别看 [y_hint](../reports/y_hint.md) 及 [p05](../reports/p05.md)。在 clean 同批，p04 → y_hint 只节时 0.012%，y_hint → p05 再节时 13.518%。C 的溢出行末列有更大值，进入粗桶的目标名次为 2047，直接取第 2048 名会错。修复位图的 ballot、LDS 复用也各有独立对照，见 [z_vote](../reports/z_vote.md) 与 [z_union](../reports/z_union.md)。
- 主线终点 q09 与原版还原终点 r22 分别为 4.141 和 4.269 ms，C 两序平均节时 3.080%。跨输入复核（本地）中，q09 在 L 更快，在 H、Z、F 更慢。H 的起点分布也有改变，热桶收益看同一 H 下的 [r16 → r17](../reports/r17.md)。

## 复核

在 topk-v2 目录执行。第一条仅读取本地证据。提供 SGLang 仓库路径时同时对照上游 Git 对象。

```bash
python3 -B acceptance/audit.py
python3 -B acceptance/audit.py "$G"
```

上机复测需加载 DTK 26.04.1，选择空闲 gfx938 设备。独立参考在 [test.sh](../tools/test.sh) 生成 .so 后运行，分别传入各构建目录的库。它需要 HIP 版 PyTorch 和 NumPy。

```bash
DEVICE="${DEVICE:?}" bash acceptance/standalone.sh
HIP_VISIBLE_DEVICES="${DEVICE:?}" python3 acceptance/check_outputs.py ./*.so
```

[实际分发复测](check_dispatch.py)使用与 [upstream.sh](../tools/upstream.sh) 相同的源码、PYTHONPATH 和 JIT 配置。在导出 sg 与 lightop 的目录运行脚本，保留三个分发环境变量未设置。
