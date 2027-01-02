# CUDA Kernel 代码规范

1. 先确定线程分工, 再写索引. 变量就近声明并尽量用 `const` 或 `constexpr`. 临时坐标和指针放在首次使用的循环或最小的 `{}` 中. 跨迭代的累加器、预取片段和同步状态只保留到最后一次消费.
2. 矩阵坐标用 `<ld|st>_<gmem|smem|reg>_<大写矩阵名>_<r|c>`. 从源读用 ld, 向目标写用 st. r 和 c 分别是对应存储布局中的行和列, 以元素计. 指针可去掉末尾的 r/c. 原始地址、字节偏移、流水槽、分片和计数器分开表达.
3. 按每个参与线程搬运多少元素写循环. 分清每线程总量、每次指令宽度和各次跨度. 分别写源和目标坐标, 明示 padding、转置、XOR、面板和尾部掩码. 不把跨行或跨面板的多次搬运写成一次连续访问.
4. 明确寄存器片段的物理布局. `ldmatrix` 提供地址的 lane 与收到片段的 lane 可不同. WGMMA SS 按 warpgroup 描述共享面板, 不虚构每线程独立加载. 写回从寄存器的行列映射到目标行列. 分片归约还要标清每线程读写的部分和与负责同步的线程.

例如 256 个线程把 A 的 128x16 面板搬到共享内存, 每线程一条 16 B 向量, 每个 FP16 为 2 B.

```cuda
constexpr int elems = 128 * 16 / 256;
const int ld_gmem_A_r = tile_r + tid * elems / 16;
const int ld_gmem_A_c = tile_k + tid * elems % 16;
const int st_smem_A_r = tid * elems / 16;
const int st_smem_A_c = tid * elems % 16;
const half *ld_gmem_A = A + ld_gmem_A_r * K + ld_gmem_A_c;
half *st_smem_A = panel + st_smem_A_r * 16 + st_smem_A_c;
*reinterpret_cast<int4 *>(st_smem_A) = *reinterpret_cast<const int4 *>(ld_gmem_A);
```

参考 [FA2 的搬运方式](../../../../flash-attention/mainline/fa2_share_kv.cu). 保留原有对齐、线程映射、指令顺序与屏障. 纯格式改写要对照目标机器码、校验输出和报告锚点. 若机器码变化, 重新采集受影响的数据后再引用.
