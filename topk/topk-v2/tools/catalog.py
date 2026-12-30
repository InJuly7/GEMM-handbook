"""Version relationships, rationale and upstream location in 236bc3a6."""

# stage 0 = selector, 1 = repair. The lesson is a related classroom experiment.
radix = "radix-histogram-select"
bitmap = "packed-predicate"
grid = "persistent-scheduling"
vec = "vectorized-load-store"
atomic = "atomic-contention"
reuse = "smem-storage-reuse"
scan = "parallel-prefix-scan"
wide = "thread-coarsening"
swiz = "smem-swizzle"
base = [
    (
        "父提交的精确选择",
        radix,
        1,
        "I510old",
        "粗筛溢出后，旧版在有序 FP32 键上做 32 次二分计数，再按 1024 列分块做两次排名。",
    ),
    (
        "每行一个修复块",
        grid,
        1,
        "K846",
        "把修复网格从 CU 数扩大到行数。每 CU 最多容纳两个块，小网格可能只占一半驻留槽。检查修复耗时与空块代价。",
    ),
    (
        "队列覆盖全部行",
        grid,
        1,
        "P134",
        "容量由 72 扩到 856。850 个溢出行可以直接按队列寻址，省去扫描标记，但处理顺序受原子入队影响。",
    ),
    (
        "省去完整队列的行标记",
        grid,
        0,
        "K286",
        "完整队列不走扫描，省掉每个溢出行的 out[0] 写入。只看选择阶段的写指令，短队列仍需保留标记。",
    ),
    (
        "粗筛后提前入队",
        radix,
        0,
        "I789",
        "阈值桶超过 2048 就停止收集。850 行应少读一遍分数，另 6 行仍要收集。检查选择读数和 LDS 竞争。",
    ),
    (
        "传递粗桶与桶内名次",
        radix,
        0,
        "K288",
        "把桶号和桶内名次写进 out[1]。消费者仍按全键搜索，预期多一次写且不缩短修复。",
    ),
    (
        "每轮处理 9 位",
        radix,
        1,
        "I579",
        "用 512 桶直方图做四轮精确选择，替换 32 轮二分。分数扫描减少，集中输入会增加同桶原子竞争。",
    ),
    (
        "修复阶段对齐宽读",
        vec,
        1,
        "I593",
        "对齐主体由每线程读一个 float 改成一个 float4，两端最多各 3 个标量。检查 VMEM 读指令和 128 位加载。",
    ),
    (
        "合并 lane 0 同桶票数",
        atomic,
        1,
        "I602",
        "每个物理 wave 用 ballot 合并与 lane 0 相同且有效的 digit。预期热点冲突下降，额外投票和置换可能抬高 VALU。",
    ),
    (
        "直方图分成八份",
        atomic,
        1,
        "I567",
        "按线程号低三位分到八个直方图，再汇总同一 digit。只分副本时仍可能映射到同一个 bank，检查 LDS 与冲突。",
    ),
    (
        "桶号与分片号异或",
        swiz,
        1,
        "I588",
        "更新和归并都用 digit XOR shard。同一 digit 在八份中的低位不同，预期冲突减少，代价是额外寻址。",
    ),
    (
        "只在有效粗桶中精排",
        radix,
        1,
        "I570",
        "由 FP16 舍入中点和桶内名次缩到两轮。负中点须排除下界。零、非正规边界、Inf 和 NaN 等走四轮，对照 Z 的读数。",
    ),
    (
        "用位图按索引合并胜者",
        bitmap,
        1,
        "I631",
        "把排名窗口从 1024 扩到 32768。先按索引裁剪同分位，再补严格胜者，最后按位序写回。检查前缀排名减少能否抵消重读。",
    ),
    (
        "暂存严格胜者",
        reuse,
        1,
        "I643",
        "严格大于阈值的索引最多 2047 个。暂存后直接回填位图，免去一次整行扫描，代价是 LDS 数组和原子分配。",
    ),
    (
        "修复位图每线程四字",
        wide,
        1,
        "I630",
        "单窗口从 32768 扩到 131072。每行从四个排名窗口降到一个，尾部仍执行掩码判断，观察 LDS 和寄存器。",
    ),
    (
        "修复位图转置",
        swiz,
        1,
        "I637",
        "按字平面索引，让相邻线程读连续地址。构建、裁剪、合并和重读的地址必须一致，观察冲突与额外地址计算。",
    ),
    (
        "四路展开位图循环",
        "loop-unroll",
        1,
        "I638",
        "只改变 128 次扫描循环的展开提示。用静态加载和等待指令核实编译器是否改变循环体。",
    ),
    (
        "线程累积首尾热桶",
        atomic,
        0,
        "I970",
        "首末有效值同桶才把该桶计数留在线程内，其他元素照常分类。C 的末值为正无穷，重点看 H 的选择冲突。",
    ),
    (
        "逻辑 warp 汇总热桶",
        "hierarchical-reduction",
        0,
        "I982",
        "每 32 个线程归约后只更新一次热桶。在 H 看 LDS 更新减少能否抵消 shuffle，C 的溢出行不满足首尾同桶。",
    ),
    (
        "快路位图固定四字",
        wide,
        0,
        "K292",
        "未溢出行改为每线程四个字。F 的末位有胜者，无法提前退出，应减少窗口数。短行可能付出多余清零成本。",
    ),
    (
        "快路位图转置",
        swiz,
        0,
        "I510",
        "把快路清零、置位与读取统一改成字平面。用 F 让全部行走快路，检查 LDS 冲突。",
    ),
    (
        "快路按行长选字数",
        wide,
        0,
        "K293",
        "按 32768 和 65536 分界选择一、二或四字。S 和 M 检验短行是否少做工作，F 检查四字路径开销。",
    ),
    (
        "修复网格上限 8×CU",
        grid,
        1,
        "K846",
        "把修复网格限制为 min(行数, 8×CU)。减少低溢出时的空块，高溢出时部分 CTA 要再取一行。",
    ),
]
meta = {}


def add(name, parent, batch, desc):
    meta[name] = (parent, batch, *desc)


for i, desc in enumerate(base):
    add(f"r{i:02}", f"r{i - 1:02}" if i else None, "series", desc)
for i, j in enumerate([0, 4, 6, 7, 8, 11, 12, 13]):
    desc = base[j]
    if i == 5:
        desc = (
            *desc[:-1],
            "选择端通过 out[1] 传桶和名次，修复端据此缩到两轮。缺少桶内名次会选错阈值。仅传提示的成本见 y_hint。",
        )
    add(f"p{i:02}", f"p{i - 1:02}" if i else None, "final", desc)
for tag, j in dict(
    grid=1,
    queue=2,
    cap=22,
    wide=14,
    shard=9,
    unroll=16,
    hot=17,
    norepairbreak=12,
    hint=5,
).items():
    desc = base[j]
    if tag == "cap":
        desc = (
            "直接扩到 576 个块",
            grid,
            1,
            "K846",
            "固定旧队列，只把 72 个块扩大到 576 个。用 y_grid 比较全网格和带上限网格的尾部。",
        )
    if tag == "hot":
        desc = (
            "复核热桶汇总路径",
            atomic,
            0,
            "I970",
            "同时恢复热桶路径及其 warp 汇总，检验 C 的非命中开销。单项归因分别看 r17、r18。",
        )
    if tag == "norepairbreak":
        desc = (
            "修复遍历所有窗口",
            bitmap,
            1,
            "I633",
            "取消写满 K 项后的退出。C 在行末有必选值，本来就要遍历每个窗口，用这个负对照检查控制开销。",
        )
    add("y_" + tag, dict(queue="y_grid", hint="p04").get(tag, "p07"), "clean", desc)
for i in (1, 2):
    step = ("直方图", "收集")[i - 1]
    loc = ("I974", "I1008")[i - 1]
    add(
        f"x_late{i}",
        "r00",
        "series",
        (
            step + "取消下一向量预取",
            "software-prefetch",
            0,
            loc,
            "本遍历仍按 float4 读取，改为使用前加载。若预取有效，等待读取的代价会增加。另一遍保持不变。",
        ),
    )
    add(
        f"x_scalar{i}",
        f"x_late{i}",
        "series",
        (
            step + "改成标量读取",
            vec,
            0,
            loc,
            "在本遍已取消预取的前提下，按线程连续地址每次读一个分数。只观察本遍对选择读指令的影响。",
        ),
    )
for prefix, parent in [("x", "r06"), ("y", "p02")]:
    add(
        prefix + "_scalar4",
        parent,
        "clean",
        (
            "标量读取连续四项",
            wide,
            1,
            "I593",
            "保留向量版的头尾和线程分工，主体用 volatile 标量阻止合并。对照真正宽读时须考虑 volatile 对调度的影响。",
        ),
    )
for tag, parent, title, lesson, k, loc, why in [
    (
        "coarse11",
        "r00",
        "粗桶改为 11 位",
        radix,
        0,
        "I838",
        "缩小直方图，但相邻值更容易挤入同一桶。以队列计数及 LDS 用量检验。",
    ),
    (
        "serial",
        "r00",
        "串行累加前序 warp",
        scan,
        0,
        "I780",
        "用循环读取先前各组之和替换跨组归约，检查额外 LDS 指令。组内扫描保持不变。",
    ),
    (
        "allscan",
        "r00",
        "全部长行交给修复",
        radix,
        0,
        "K264",
        "绕过粗筛，所有超过 K 的行都使用精确修复。C 只多修 6 行，不能外推到正常低溢出输入。",
    ),
    (
        "noexit",
        "r00",
        "快路不提前退出",
        bitmap,
        0,
        "I536",
        "写满 2048 以后仍遍历窗口。P 的胜者全在首个窗口，理论上每行多处理三个窗口。",
    ),
    (
        "bits8",
        "r06",
        "每轮改成 8 位",
        radix,
        1,
        "I541",
        "保持四轮满键搜索，把桶数降到 256。比较清零成本和较粗 digit 带来的冲突。",
    ),
    (
        "noballot",
        "r12",
        "逐项原子置位",
        bitmap,
        1,
        "I641",
        "同分命中改成 atomicOr，先清空位图并同步。稀疏命中可省去每个 wave 的显式打包。",
    ),
    (
        "separate",
        "r12",
        "为位图单独分配 LDS",
        reuse,
        1,
        "I543",
        "取消复用失效直方图的 union。比较每块 LDS 增量及资源允许的驻留块数。",
    ),
    (
        "reg2",
        "r00",
        "两向量路径切到流式",
        "register-reuse",
        0,
        "K273",
        "R 的行全部命中两向量分支。改走流式会多读一次分数，但可能节省寄存器。",
    ),
    (
        "reg4",
        "r00",
        "四向量路径切到流式",
        "register-reuse",
        0,
        "K275",
        "T 的行全部命中四向量分支。改走流式会多读一次分数，检查选择读数。",
    ),
]:
    add("x_" + tag, parent, "series", (title, lesson, k, loc, why))
for i, j in enumerate([12, 13, 14, 1, 2, 3, 22], 6):
    desc = base[j]
    if i == 6:
        desc = (
            "单字位图按索引排名",
            bitmap,
            1,
            "I631",
            "以独立 LDS 位图记录同分项，先清零再 atomicOr。重读严格胜者并合并，使每次排名覆盖 32768 个位置。",
        )
    add(f"q{i:02}", f"q{i - 1:02}" if i > 6 else "p05", "final", desc)
for tag, parent, j in [("grid", "q07", 1), ("trans", "q09", 15), ("unroll", "q09", 16)]:
    add("z_" + tag, parent, "final", base[j])
add("z_cap", "z_grid", "final", base[22])
add("z_exit", "q07", "final", meta["y_norepairbreak"][2:])
add(
    "z_rank",
    "p00",
    "final",
    (
        "串行计算块内排名",
        scan,
        1,
        "I468",
        "用 32 次 LDS 读取与累加代替第二级 warp 前缀扫描，检验每轮排名开销。快路输出也调用此函数。",
    ),
)
for name, parent in [("z_vote", "q06"), ("z_ballot", "q09")]:
    add(
        name,
        parent,
        "final",
        (
            "用 ballot 构造同分位图",
            bitmap,
            1,
            "I641",
            "由每组 32 个 lane 的首线程写一个掩码，省掉清零与逐项原子操作。C 的同分项很少，检查固定写入代价。",
        ),
    )
for name, parent in [("z_union", "q06"), ("z_merge", "z_ballot")]:
    add(
        name,
        parent,
        "final",
        (
            "位图复用直方图空间",
            reuse,
            1,
            "I543",
            "直方图在完成选阈值后失效。用 union 共享 LDS，检查节省的字节能否提高资源驻留上限。",
        ),
    )
for tag, title, where in [
    ("histread", "按标量读四个桶", "I761"),
    ("histwrite", "按标量清零四个桶", "I957"),
]:
    name = "h_" + tag
    add(
        name,
        "r00",
        "lds",
        (
            title,
            vec,
            0,
            where,
            "保持每线程四个相邻槽位，去掉显式向量。先核对 ds_read_b128 或 ds_write_b128 是否被编译器保留。",
        ),
    )
    add(
        name + "_forced",
        name,
        "lds",
        (
            title + "并限制合并",
            vec,
            0,
            where,
            "只给对应 LDS 访问加 volatile。检查宽指令是否减少，注意它同时约束调度。",
        ),
    )
