# 性能主线 · 10 个独立文件

[实测和输入边界](../README.md) · [正逆序、噪声与报告](../reports/route.md) · [从还原版重建的理由](../coverage.md)

按下面顺序读取。保留构建时路径，方便对照哈希。**p05 后接 q06**。本目录的 p06、p07 是剪裁前的对照，使用 ballot 和共享空间复用，不进入主线。

| 阶段 | 独立源码，按直接父版顺序 |
|---|---|
| 选择 | [p00](p00.cu) → [p01](p01.cu) |
| 找阈值 | [p02](p02.cu) → [p03](p03.cu) → [p04](p04.cu) → [p05](p05.cu) |
| 输出与调度 | [q06](../trial/q06.cu) → [q07](../trial/q07.cu) → [q08](../trial/q08.cu) → [q09](../trial/q09.cu) |

从 topk-v2 目录把这 10 份文件单独取出即可构建，无需 SGLang 或 LightOp 头文件。在空闲 gfx938 上运行末版的示例见下。DEVICE 指向已经确认空闲的设备。

```bash
dir=$(mktemp -d)
cp mainline/p{00..05}.cu trial/q{06..09}.cu "$dir/"
cd "$dir"
source /opt/dtk/env.sh
hipcc -O3 -std=c++20 --offload-arch=gfx938 q09.cu -o q09
HIP_VISIBLE_DEVICES=${DEVICE:?} ./q09 C 13
```
