"""Per-kernel teaching notes. All numbers in braces come from this launch's KDA data."""

# Each candidate names a direct measured edge, target and cost counters, and
# the source fragment to show when the reader gets to that implementation.
LESSONS = {
    "p00_thread4": dict(
        title="SIMT 每线程 4x8",
        summary="直接从全局内存取 A 和 B. 重复加载和取数等待限制了发射.",
        work="8 个 warp 按 M 方向 2 组, N 方向 4 组覆盖 CTA. 每 4 个 lane 分一行的 32 列. "
             "每个线程累加相隔 8 行的 4 行, 每行连续 8 列. 一次取 4 个 half2 的 B, 供 4 行复用.",
        cta="64x128x32", warp="32x32x32", stages=0,
        bottleneck="每线程在每个 K 位置读 4 个 A 标量和 4 个 B 向量. "
                   "L1 命中率虽有 {l1}, 但每调度器每活跃周期仅 {eligible} 个 warp 可发射. 优先减少重复加载.",
    ),
}

# title, code locator on the baseline, observation, analysis, strategy, counters
CANDIDATES = {
    "p01_thread8": (
        "每线程从 4 行扩至 8 行", "constexpr int rows = 4",
        "普通全局读共 {ldg} 百万条, 长依赖占 PC 样本的 {long}, 远高于计算管线限流的 {math}.",
        "同一段 B 在相邻的 M 向 CTA 中反复读取. 增大每线程行数能让一次 B 加载服务更多输出, 但不会减少每个输出所需的乘加.",
        "把每线程的累加器从 4x8 扩至 8x8, CTA 高度随之翻倍. 预计 B 加载次数减半, 代价是更多寄存器可能压低驻留率.",
        ("ldg", "long", "reg", "occupancy"),
    ),
}

SIMT = ("8 个 warp 排成 2x4, 每个覆盖 64x32 个输出. 每 4 个 lane 平分一行的 32 列, "
        "每线程计算相隔 8 行的 8 行, 每行连续 8 列. ")


def lesson(n, title, summary, work, stages, focus, anchor, changes, takeaway, choice,
           *, cta="128x128x32", warp="64x32x32", fragments=(), **extra):
    LESSONS[n] = dict(title=title, summary=summary, work=work, cta=cta, warp=warp, stages=stages,
                      bottleneck=focus, anchor=anchor, changes=changes, takeaway=takeaway,
                      choice=choice, fragments=fragments, **extra)


lesson("p01_thread8", "每线程 8x8",
       "一次读取的 B 供 8 行复用, 换来更大的寄存器开销.",
       SIMT + "每步沿 K 读 8 个 A 标量和 4 个 B 的 half2, 更新 32 个 half2 累加器.", 0,
       "同时沿 N 切分的 4 个 warp 都要读相同的 A, 且单个调度器每活跃周期仅 {eligible} 个可发射 warp.",
       "half2 acc",
       {"ldg": "CTA 数减半, B 的加载次数随之减少", "reg": "每个线程的输出累加器翻倍",
        "occupancy": "寄存器压力增大, 可驻留 warp 减少"},
       "M 方向的 CTA 高度从 64 扩至 128, 同一 B 元素复用次数翻倍. 虽然驻留率降低, 整核仍节时 {gain}.",
       "A 让全局读扇区数下降约 87.5%. 即使引入共享读冲突和屏障, 减少重复全局访问仍带来净收益.")

CANDIDATES["p02_stage_a"] = (
    "跨 warp 复用 A", "half2 a =",
    "全局读为 {ldg} 百万条, 共 {readsec} 百万扇区. L1 命中率达 {l1}, 但普通共享读为 {shared}.",
    "同一行的 A 被多个 lane 和 warp 请求. 即使命中缓存, 重复的加载指令和地址计算仍需发射.",
    "由 CTA 协作把 128x32 的 A 分两片暂存到共享内存, 供各 warp 读取. 代价是同步和潜在的 bank 冲突.",
    ("ldg", "readsec", "shared", "conflict", "barrier"),
)

lesson("p02_stage_a", "CTA 共用 A",
       "每块 A 由整个 CTA 合作搬运一次. 重复全局加载减少, 共享读冲突随之出现.",
       SIMT + "线程分两次各搬 8 个 A 元素, CTA 同步后从共享内存取 A, 仍直接读取全局 B.", 1,
       "长依赖仍占 {long} 的 PC 样本. 每个 K 位置, 不同输出行的线程反复请求同一段 B.",
       "half *sa =",
       {"ldg": "全局 A 只按 CTA 搬运一次", "shared": "A 的多次消费改走共享内存", "conflict": "共享读引入 bank 冲突"},
       "两次 CTA 同步分别防止提前读和提前覆盖. 节时 {gain}, 即使长依赖样本占比上升, 占比也不能直接换算成绝对等待时间.",
       "A 显著减少全局加载, 虽然 DRAM 读取量增加, 整核依然提速.",
       fragments=("half *sa =", "constexpr int elems", "int x = tid", "sa[p * 2048", "__syncthreads();", "half2 a ="))

CANDIDATES["p03_stage_b"] = (
    "把 B 也暂存到共享内存", "b[st_reg_B_c] =",
    "普通全局读为 {ldg} 百万条, 长依赖占 PC 样本的 {long}, 高于短依赖的 {short}.",
    "两个 M 向 warp 和同一 warp 中不同行的线程共享 B 的列范围. 当前 B 的复用依靠缓存, 每个读者都要发出请求.",
    "用现有同步点一起发布 B 的 32x128 分块, 让多个线程复用. 需要再占 8 KiB 共享内存, 并可能增加共享访问等待.",
    ("ldg", "read", "long", "shared", "occupancy"),
)

lesson("p03_stage_b", "CTA 共用 B",
       "将 B 的重复读取转到共享内存, 全局请求更少, DRAM 读取量反而上升.",
       SIMT + "每个 K32 分两片搬运, 每线程为 A 和 B 各复制 16 个标量. 整块同步后读共享内存做 half2 乘加.", 1,
       "每个线程仍逐个复制 half, 仅全局读与共享写就各有 {ldg} 百万条. 优先压缩搬运指令.",
       "*sb = smem",
       {"ldg": "相同 B 值在 CTA 内复用", "shared": "B 改从共享内存读取", "read": "实际显存读取增加, L2 命中率也下降"},
       "两块共享缓冲合计 16 KiB. 减少加载指令和长依赖等待后节时 {gain}, 不能把收益归因于减少显存流量.",
       "A 减少全局读和共享写指令, 即便短依赖样本占比提高, 配对结果仍有净收益.",
       fragments=("half *sb =", "int LDB", "sb[p * 2048", "b[st_reg_B_c] ="))

CANDIDATES["p04_vector_a"] = (
    "A 改用 16 B 向量搬运", "sa[p * 2048 + (st_smem_A_r",
    "普通全局读和共享写各 {ldg} 百万条, 源码中每条 A 拷贝只传 2 B.",
    "A 的每个 K16 片段在行内连续, 可分给两个线程各取 8 个 half. 向量化能减少指令, 不一定减少访存扇区.",
    "让两线程分担一行, 用一次 16 B 的读写搬 8 个元素. 要保证两端地址对齐, 并检查共享写冲突.",
    ("ldg", "stshared", "readsec", "wconf", "short"),
)

lesson("p04_vector_a", "A 向量搬运",
       "A 每次搬 8 个 half. 拷贝指令减少, 全局读扇区数保持不变.",
       SIMT + "每个 K16 面板中, 两个线程合作拷贝 A 的一行, 每线程用 int4 搬 16 B. B 仍逐个 half 搬运.", 1,
       "A 已向量化, B 仍按标量拷贝. 全局读仍有 {ldg} 百万条, 共享写有 {stshared} 百万条.",
       "const int st_smem_A_r",
       {"ldg": "A 的 8 次标量读合并成一次向量读", "readsec": "读取同一批数据, 扇区总数未变", "wconf": "共享写冲突小幅增加"},
       "行跨度和 K16 起点均保证 16 B 对齐. 指令减少带来 {gain} 节时, 不能外推到未对齐的切片.",
       "A 继续减少搬运指令. 全局读扇区数没有下降, DRAM 读取量还有增加, 收益来自指令路径的改善.",
       excerpts=[("A 的线程起点", ["ld_gmem_A_r =", "ld_gmem_A_c ="], ["ld_gmem_A_r =", "ld_gmem_A_c ="]),
                 ("搬运宽度", ["sa[p * 2048"], ["int4 *>(st_smem_A)"])])

CANDIDATES["p05_vector_b"] = (
    "B 改用 16 B 向量搬运", "sb[p * 2048 + (st_smem_B_r",
    "普通全局读有 {ldg} 百万条, 仍需处理 {readsec} 百万扇区. B 的每行有 128 个连续 half.",
    "每个 K16 面板里, 一个线程用一次向量拷贝处理 A, 却要为 B 做 8 次标量拷贝. B 成了搬运指令的主要来源.",
    "将 16 个线程分配给 B 的同一行, 每线程连续复制 16 B. 向量地址须对齐, 并须复查共享写冲突和 DRAM 读取量.",
    ("ldg", "stshared", "readsec", "read", "wconf"),
)

lesson("p05_vector_b", "B 向量搬运",
       "A 和 B 均以 16 B 为单位加载. 拷贝指令减少后, 主要工作转到共享读取与 half2 乘加.",
       SIMT + "每个 K16 面板由两个线程复制 A 的一行, 16 个线程复制 B 的一行. 每线程对 A 和 B 各搬 16 B.", 1,
       "全局读已经降至 {ldg} 百万条, 普通共享读却有 {shared} 百万条. SIMT 路径仍需按每对元素组织乘加.",
       "const int st_smem_B_r",
       {"ldg": "每线程每片只需一次 B 向量读", "stshared": "对应的共享写也合并", "read": "实际 DRAM 字节未随指令减少"},
       "同一行的每组 8 个连续 half 以 int4 读写, 要求起点按 16 B 对齐. 两序平均节时 {gain}.",
       "A 大幅压缩动态指令, 即使出现局部内存访问仍最快. B 的写扇区数接近减半, 但共享读指令增加, 两组输入均回退.",
       excerpts=[("B 的线程起点", ["ld_gmem_B_r =", "ld_gmem_B_c ="], ["ld_gmem_B_r =", "ld_gmem_B_c ="]),
                 ("搬运宽度", ["sb[p * 2048"], ["int4 *>(st_smem_B)"])])

CANDIDATES.update({
    "p06_mma": (
        "用 warp 级 MMA 计算", "__hfma2(",
        "HMMA FP16 的持续峰值占比为 {hm}, 动态 warp 指令有 {指令} 百万条, 其中普通共享读占 {shared} 百万条.",
        "half2 每条线程指令只处理两对元素. 固定的整块形状可让整个 warp 协作处理一个 16x8x16 矩阵乘加.",
        "换用 m16n8k16, 让每个 lane 按指令约定装配片段并写回对应元素. 片段映射与 MMA 不可拆开, 寄存器压力可能导致溢出.",
        ("hm", "指令", "shared", "local", "barrier"),
    ),
    "q01_lanes": (
        "仅重排 SIMT 的列归属", "const int ld_smem_B_c = wn",
        "全局写请求对应 {writesec} 百万扇区. 写完 64 MiB 的 C 按 32 B 一扇区算, 理想连续覆盖只需约 2.097 百万扇区.",
        "四个相邻 lane 在同一次写中相隔 8 列. 缩短间距可能提高单条指令覆盖的扇区利用率.",
        "把相邻 lane 的列间距改成 2, 同步调整 B 读取和 C 写回的列号. 代价是原来的连续共享读可能被拆开.",
        ("writesec", "shared", "wconf", "reg"),
    ),
})

MMA = ("8 个 warp 排成 2x4, 各管 64x32 输出. 每个 K32 分两次 K16, 每次由全 warp 执行 4x4 条 m16n8k16. "
       "每线程累加 64 个 FP16 元素, 以相隔 8 行的两组 half2 分片写回. ")

lesson("p06_mma", "warp 级 MMA",
       "将逐对乘加换成 Tensor Core 矩阵乘加, 指令数锐减. A 和 B 片段仍由线程手动组装.",
       MMA + "每线程按 16 B 向量搬运 A 和 B, 在共享内存中交换数据.", 1,
       "每个调度器每活跃周期只有 {eligible} 个可发射 warp. MMA 前手动装配片段, 还产生了 {local} 个局部内存读写扇区.",
       "HMMA16816(acc",
       {"hm": "转到稠密 Tensor Core 路径", "指令": "每次矩阵操作覆盖更多乘加", "local": "片段和累加值并存, 出现寄存器溢出"},
       "片段布局随指令一起改变, 无法单独归因给写回重排. 编译日志记录 56 B 溢出写和 52 B 溢出读, 整体仍节时 {gain}.",
       "A 将普通共享读指令减半, 局部内存访问也减少. 短依赖占比上升, 仍需继续检查共享读取.",
       fragments=("half2 acc", "uint32_t acc", "ra[st_reg_A_r][st_reg_A_c]", "rb[st_reg_B_c][st_reg_B_r]", "bp[(ld_smem_B_r + 1)", "__hfma2(",
                  "HMMA16816(acc", "ra[ld_reg_A_r][0]", "rb[ld_reg_B_c][0]", "acc[st_reg_C_r][st_reg_C_c][1]);", "const int st_gmem_C =", "C + st_gmem_C"))

CANDIDATES["p07_ld_a"] = (
    "用 ldmatrix.x4 装载 A", "ra[st_reg_A_r][st_reg_A_c] =",
    "普通共享读有 {shared} 百万条, 读冲突有 {conflict} 百万次, HMMA 稠密路径仅达到持续峰值的 {hm}.",
    "为组成 A 的 16x16 片段, 每个 lane 要计算四个地址并加载四份数据. warp 级片段加载可以直接得到指令需要的分布.",
    "让各 lane 提供行地址, 用 ldmatrix.x4 取代手动组装 A, B 保持原样. 共享内存布局不变, 因此冲突与短依赖可能仍在.",
    ("shared", "local", "hm", "short", "conflict"),
)

lesson("p07_ld_a", "A 的矩阵片段加载",
       "ldmatrix.x4 接管 A 的片段加载, 普通共享读减半. B 仍按行距 128 手动拼装.",
       MMA + "每线程在两个 K16 面板各搬 A 和 B 的一个 16 B 向量, 再由 warp 用 ldmatrix.x4 分发 A.", 1,
       "普通共享读已减少, 但共享读冲突仍有 {conflict} 百万次, 短依赖占 PC 样本的 {short}. 检查 B 的行距和片段加载.",
       "LDMATRIX_X4(ra",
       {"shared": "A 改用矩阵加载, 不再算作普通共享读", "local": "局部内存扇区数下降", "short": "短依赖在样本中的占比上升"},
       "每个 lane 提供一段 16 B 的首地址, 由 warp 协作装入片段. 节时 {gain}, 但共享读冲突几乎没变.",
       "A 让读冲突减少约四分之三. B 消除了普通共享读, 但冲突和寄存器用量上升, 两组输入都变慢.",
       fragments=("int ld_smem_A_", "ra[st_reg_A_r][st_reg_A_c]", "uint32_t ld_smem_A =", "LDMATRIX_X4(ra"))

CANDIDATES.update({
    "p08_pad_b": (
        "B 行尾填充 8 个 half", "constexpr int LDB",
        "共享读冲突为 {conflict} 百万次, 远多于写冲突的 {wconf} 百万次. B 的行跨度是 256 B.",
        "按 32 个 4 B bank 计算, 相邻行相差 64 个 bank, 同列落在相同 bank. 跨行装配 B 可能因此串行化.",
        "把 B 的共享行距改成 136 个 half, 使相邻行错开 4 个 bank. 每 CTA 多用 512 B, 还需检查写入冲突.",
        ("conflict", "short", "hm", "wconf", "smem"),
    ),
    "q02_ld_b": (
        "保持行距 128, 仅替换 B 的加载", "rb[st_reg_B_c][st_reg_B_r] =",
        "A 已用矩阵加载, 仍有 {shared} 百万条普通共享读, 每调度器每活跃周期仅 {eligible} 个可发射 warp.",
        "手动拼装一个 B 寄存器要沿 K 读两个 half 再移位合并. 转置片段加载可合并这组操作, 但没有消除同列的 bank 重合.",
        "用 ldmatrix.x2.trans 装入 B, 保持原共享布局. 复查冲突和寄存器压力是否抵消指令节省.",
        ("shared", "conflict", "reg", "occupancy"),
    ),
})

lesson("p08_pad_b", "B 共享行距填充",
       "B 相邻行错开 4 个 bank, 共享读冲突大幅减少. 每个 CTA 多用 512 B.",
       MMA + "每线程各搬两份 A 和 B 的 16 B 向量. A 用矩阵加载, B 按新行距手动组装.", 1,
       "计算管线限流占 {math}, 已高于短依赖的 {short}. B 仍需沿 K 手动拼装, 要实测简化加载能否改善整核.",
       "constexpr int LDB",
       {"conflict": "同列跨行的起始 bank 错开", "short": "共享数据相关的短依赖占比降低", "smem": "每行预留 8 个 half, 共 32 行"},
       "只改变共享内存中 B 的行距, 全局 B 仍连续. 读冲突减少约 75%, 写冲突略有增加, 最终节时 {gain}.",
       "本轮先比较四个单项.", fragments=("constexpr int LDB", "constexpr int BPad"))

lesson("async_a", "只异步搬运 A",
       "A 直接进入共享内存, B 仍经寄存器中转. 提交后立即等待, 不跨块重叠.",
       MMA + "每线程分别搬运两个 16 B 的 A 和 B 向量. A 发 cp.async.ca, B 同步搬运. 每个 K32 提交并等待后做 CTA 同步. A 用 ldmatrix, B 手动组装.", 1,
       "B 仍需普通共享读和手动拼装.", "CP_ASYNC_CA(uint32_t",
       {"ldg": "只剩 B 的普通全局读", "ca": "A 改用异步拷贝", "barrier": "等待仍在当前块内", "hm": "矩阵管线利用率上升"},
       "仅替换 A 的搬运链路就节时 {gain}. 不能把节时归给跨块预取.", "")

lesson("matrix_b_async_a", "B 转置矩阵加载",
       "B 改由转置 ldmatrix 直接生成寄存器片段. 代价是寄存器增加.",
       MMA + "每线程对 A 和 B 各搬两个 16 B 向量. A 异步, B 同步. 提交并等待后做 CTA 同步, 用 ldmatrix 取 A 和转置 B.", 1,
       "双路矩阵加载后仍有共享读冲突.", "LDMATRIX_X2_T(rb",
       {"shared": "B 无需普通共享读", "指令": "省去片段拼装", "reg": "每线程寄存器增加", "occupancy": "驻留率下降"},
       "在 A 已异步搬运时节时 {gain}. 在 pad_b 上单改 B 转置加载曾回退, 收益依赖基线.", "")

CANDIDATES["p09_ld_b"] = (
    "填充后用转置片段加载 B", "rb[st_reg_B_c][st_reg_B_r] =",
    "普通共享读仍有 {shared} 百万条, 短依赖占 {short}, HMMA 达到稠密持续峰值的 {hm}.",
    "行距填充减少了 bank 冲突, 但 B 仍需两次标量读再拼装. 现在可单独验证转置加载是否值得.",
    "用 ldmatrix.x2.trans 直接取得 B 寄存器片段, 维持 136 行距. 片段同时存活可能增加寄存器占用.",
    ("shared", "short", "reg", "occupancy", "hm"),
)

MATRIX = MMA + "每线程搬两组 A/B 向量, 随后用 ldmatrix.x4 取 A, 用 ldmatrix.x2.trans 取 B."

lesson("p09_ld_b", "B 转置片段加载",
       "本步回退. 手动拼装消失, 但寄存器压力增加. 作为后续异步搬运的历史对照保留.",
       MATRIX, 1,
       "矩阵加载后仍有 {conflict} 百万次共享读冲突. B 已经填充, A 的每行仍是连续的 16 个 half.",
       "LDMATRIX_X2_T(rb",
       {"shared": "B 转由矩阵加载, 普通共享读计数归零", "reg": "B 片段改由 warp 协作加载后寄存器数增加",
        "occupancy": "可驻留 warp 减少", "hm": "有效矩阵发射未改善"},
       "节时 {gain}, 未达到现行准入条件. [后续消融](../../../mainline/report/async_a.md)显示可在仅 A 异步时重新评估该技术.",
       "A 让共享读冲突接近零, 写冲突也没有增加. 本项收益只能相对 10 版解释.",
       excerpts=[("读取 B", ["ld_smem_B_r =", "ld_smem_B_c =", "rb[st_reg_B_c][st_reg_B_r]", "bp[(ld_smem_B_r + 1)"],
                  ["bp + (lane", "LDMATRIX_X2_T(rb"])])

CANDIDATES["p10_xor_a"] = (
    "对 A 的共享列地址做 XOR 置换", "const int physical",
    "共享读冲突达 {conflict} 百万次, 写冲突为 {wconf} 百万次. A 的行距为 32 B, 每 4 行重复起始 bank.",
    "ldmatrix.x4 会让多个 lane 同时提供行地址. 相隔 4 行的同一半行可能竞争相同 bank, 单看总冲突数还不能确认全来自 A.",
    "根据行号第 2 位交换 A 的两个 16 B 半行, 写入与读出使用相同 XOR. 多出地址计算, 需要检查写冲突.",
    ("conflict", "wconf", "short", "hm"),
)

lesson("p10_xor_a", "A 共享布局 XOR",
       "每隔 4 行交换 A 的两个半行, 显著减少共享读冲突. 取数仍经过寄存器中转.",
       MATRIX, 1,
       "共享读冲突已降到 {conflict} 百万次. 全局读与共享写各 {ldg} 百万条, 可以分开检验 A 和 B 的中转开销.",
       "const int physical",
       {"conflict": "相隔 4 行的半行访问分散到不同 bank", "wconf": "写入采用相同置换, 冲突未增加", "math": "计算管线限流在 PC 样本中占比更高"},
       "在 16 列的共享行内用 XOR 8 交换左右两段, 写与读必须同时改. 节时 {gain}, 未增加共享内存容量.",
       "A 和 B 都让普通全局读减半, 但只有 A 提速. 方向 B 的屏障等待占比升得更多, 两组输入均回退.")

CANDIDATES.update({
    "p11_async_b": (
        "仅对 B 使用异步拷贝", "int4 *>(bd)",
        "普通全局读和共享写各 {ldg} 百万条, LDGSTS 经 L1 为 {ca} 百万条. 每线程在 K32 中复制两份 16 B 的 B.",
        "B 从全局到共享需要经过通用寄存器. 直接搬运可去掉中转指令, 单槽仍须等待, 暂时不能跨块重叠计算.",
        "将 B 改成 cp.async.ca, 同一 K32 提交一组并等待完成, 再由 CTA 同步发布. 保留 A 同步加载, 核查等待开销.",
        ("ca", "ldg", "stshared", "barrier", "hm"),
    ),
    "q03_async_a": (
        "仅对 A 使用异步拷贝", "int4 *>(ad)",
        "每线程用 {reg} 个寄存器, 长依赖占 {long}, 屏障占 {barrier}. A 与 B 的每线程拷贝字节数相等.",
        "A 的 XOR 只改变共享目标地址, 仍能按 16 B 搬运. 减少中转寄存器未必足以抵消提交和等待开销.",
        "只替换 A 的向量拷贝, 保留 XOR 与同步 B. 等待异步组完成再做 CTA 屏障, 检查等待是否延长.",
        ("ca", "ldg", "reg", "barrier", "hm"),
    ),
})

lesson("p11_async_b", "B 异步搬运",
       "B 直接从全局写入共享内存, A 仍需寄存器中转. 单槽下每个 K32 都要等待完成.",
       MMA + "每线程从全局向共享内存搬运 A 和 B, A 用同步拷贝, B 用 cp.async.ca. 按 K32 提交一组并等待完成, 全 CTA 同步后才用 ldmatrix.x4 取 A, ldmatrix.x2.trans 取 B.", 1,
       "LDGSTS 与普通全局读各 {ldg} 百万条. B 已走异步路径, A 仍多一次中转, 可复用现有提交与等待.",
       "CP_ASYNC_CA(uint32_t",
       {"ca": "B 复制换成 LDGSTS", "ldg": "只剩 A 普通全局读", "barrier": "等待完成后的 CTA 同步仍有代价"},
       "提交后立即 wait_group 0, 只省掉中转, 尚未实现跨 K32 的流水重叠. 节时 {gain}.",
       "A 复用已有提交组, 驻留率提高. [只异步搬 A 的旧对照](../controls/q03_async_a.md)以 11 版为基线, 不能代替本轮测量.")

CANDIDATES["p12_async_a"] = (
    "让 A 加入 B 的异步组", "int4 *>(ad)",
    "仍有 {ldg} 百万条普通全局读和 {stshared} 百万条普通共享写, 长依赖占 {long}.",
    "A 每次也搬 16 B, 目标经 XOR 仍对齐. 由于 B 已建立提交和等待, 加入 A 不必再设一组同步.",
    "将 A 改用 cp.async.ca 与 B 交错发出, 每 K32 共用一组. 组内在途数据增多, 需检查屏障与寄存器压力.",
    ("ca", "ldg", "reg", "occupancy", "barrier"),
)

ASYNC = MMA + "每线程用 cp.async.ca 将 A 和 B 各两个 16 B 向量搬进共享内存, 每个 K32 提交一组. "
OVERLAP = ("short", "barrier", "hm", "reg", "smem")

lesson("p12_async_a", "A 的 XOR 与 B 异步搬运",
       "B 用转置矩阵加载, A 用 XOR 寻址. 双路异步搬运省掉寄存器中转, 仍需等待本组完成.",
       ASYNC + "等待完成并做 CTA 同步后, 用 ldmatrix 取 A 和转置 B.", 1,
       "长依赖和屏障分别占 {long} 和 {barrier}. 当前只有一个缓冲槽, 计算期间不能覆盖同一槽的数据.",
       "CP_ASYNC_CA(uint32_t(__cvta_generic_to_shared(st_smem_B)",
       {"conflict": "A 同步调整共享读写地址", "ldg": "B 不再经寄存器中转", "ca": "两路共用异步组", "reg": "每线程寄存器增加", "barrier": "屏障样本占比上升"},
       "两项共同节时 {gain}. 单改 XOR 回退, 单改 B 异步也未达到门槛. 详见[基线上的消融](matrix_b_async_a.md).",
       "A 只付出了容量代价, B 虽减少显存读取却未达门槛, C 的反向消融回退.",
       fragments=("const int st_smem_A_c", "const int ld_smem_A_c", "int4 *>(st_smem_B)", "CP_ASYNC_CA(uint32_t"),
       timing="本步用 followup, 方向 B 用 cleanL, A 和 C 及下方组合用 finalL (extra), 其中 dual_async 另有同批计时.",
       dependency="另记 D 为提前搬运下一块, E 和 F 分别为提前取 A 或 B 的首个 K16 片段. D 依赖双槽 A 防止覆盖. 以下直接与 dual_async 配对, 使用各组合自己的 NCU 计数.",
       combos=[
           ("A+D", "p14_pingpong", "双槽与跨块重叠", "load_tile(k, 0)",
            "本版屏障占 {barrier}, A 只增加槽数仍回退.",
            "双槽分离当前读和下一块写, 允许计算与搬运并行, 但仍要等待最慢的一组.",
            "计算当前槽前发出下一槽搬运, 换槽前排空并同步. 检查短依赖是否增加.", OVERLAP),
           ("A+E", "q06_no_overlap", "双槽与 A 首片先读", "compute_tile(0)",
            "本版短依赖占 {short}, HMMA 达到 {hm}. 仅用双槽未能提速.",
            "把 A 片段读取移到计算入口前可能调整发射顺序, 但没有下一块在途数据可供重叠.",
            "在双槽上只提前取 A 首片, 保留逐块等待, 作为关闭 D 的消融. 片段占用寄存器的时间变长.", OVERLAP),
           ("A+D+E", "p15_next_a", "重叠并先读 A 首片", "compute_tile(0)",
            "本版可发射 warp 为 {eligible} 个/调度器/活跃周期, 双槽单项没有缩短耗时.",
            "提前取 A 首片可将片段读取和使用隔开. 关闭 D 或 E 后的两项组合均回退, 支持两者存在依赖.",
            "双槽换槽同步后先读 A 首片, 再发下一块搬运, 最后消费片段. 注意寄存器与驻留率代价.", (*OVERLAP, "occupancy")),
           ("A+D+F", "q12_only_b", "重叠并先读 B 首片", "compute_tile(0)",
            "本版长依赖占 {long}, 短依赖占 {short}. 单独增加缓冲槽没有带来收益.",
            "B 首片也在 MMA 输入链上, 但转置加载和 A 的片段宽度不同, 提前量的效果可能不同.",
            "换槽后先取 B 首片, 再发下一块搬运. 保持 A 随用随取, 以 A+D 对照提前取 B 的寄存器代价.", OVERLAP),
       ])

CANDIDATES.update({
    "p13_slots": (
        "只增加一个缓冲槽", "load_tile(k, 0)",
        "动态共享内存为 {smem} KiB/CTA, 屏障占 {barrier}, 当前计算与下一块写入共用同一地址.",
        "若要重叠读写, 首先要分开两块数据. 仅增加容量本身并不会隐藏等待.",
        "分配两个槽交替使用, 暂不提前搬运, 隔离容量和地址轮转的代价.",
        ("smem", "occupancy", "long", "hm")),
    "q04_stripe": (
        "按 N 方向分条", "const int row",
        "L2 命中率为 {l2}, DRAM 读 {read} GB, 远超 A 和 B 合计约 0.201 GB.",
        "跨多个 M 块复用 B 时, 如果工作集过宽, 数据可能在再次访问前被逐出.",
        "把 N 划为 2048 列宽的条带, 缩短 B 复用距离. 需留意调度变化对 A 复用和尾波的影响.",
        ("l2", "read", "spread")),
    "q05_no_ld_b": (
        "反向消融 B 转置加载", "LDMATRIX_X2_T(rb",
        "普通共享读已为 {shared}, 寄存器仍有 {reg} 个/线程. 早期同步路径中转置加载曾回退.",
        "双路异步搬运改变了寄存器和指令开销, 早期结论需要在当前布局重新验证.",
        "保留 A 矩阵加载, 仅把 B 改回标量读与手动组装, 检验节省寄存器能否补偿额外共享读.",
        ("reg", "shared", "short", "hm")),
})

lesson("p13_slots", "双槽容量对照",
       "共享内存翻倍, 仍逐块等待. 本步回退, 用于隔离双槽的容量代价.",
       ASYNC + "第 i 块使用槽 i % 2. 等待并同步后才读取片段计算, 全部读完后再搬下一块.", 2,
       "长依赖占 {long}. 虽有两个槽, 每次提交后仍立即等到该块全部就绪, 留出了重叠空间.",
       "load_tile(k, (k / 32)",
       {"smem": "同时保留两个 K32 分块", "occupancy": "实测驻留率变化很小", "long": "未提前搬运, 长依赖没有下降"},
       "节时 {gain}. 此步不能单独通过准入. 保留它可分开测量缓冲空间和流水重叠的代价.",
       "A 显著降低长依赖占比, 但短依赖和屏障占比上升, 净收益低于 1%.",
       fragments=("constexpr int STAGES", "constexpr int Stages", "load_tile(k,", "compute_tile(0)", "compute_tile((k / 32)"),
       timing="13 版耗时列来自 cleanL, 本页所有配对均来自 finalL (extra), 使用同批 13 版复测数据.",
       dependency="另记 B 为提前取 A 首片, C 为提前取 B 首片. 固定双槽, 直接用本版与各组合在 finalL 的原始日志重算. [关闭重叠的消融](../controls/q06_no_overlap.md)以 16 版为直接基线.",
       combos=[
           ("A+B", "p15_next_a", "重叠搬运与 A 首片先读", "compute_tile((k / 32)",
            "本版长依赖占 {long}. 只重叠搬运时短依赖占比增高, 未达门槛.",
            "提前装入首片可以拉开 A 读取和使用的距离. 关闭提前搬运的 q06 也有损失, 表明需要配合.",
            "换槽同步后先取 A 首片, 接着发下一块搬运再计算. 观察寄存器压力和驻留率.", (*OVERLAP, "occupancy")),
           ("A+C", "q12_only_b", "重叠搬运与 B 首片先读", "compute_tile((k / 32)",
            "本版短依赖占 {short}, 屏障占 {barrier}. 重叠后片段等待仍需处理.",
            "转置加载 B 也在计算的依赖路径上, 提早发射的代价与 A 不同.",
            "在换槽后先装 B 首片, 再发起下一块搬运. 让 A 保持随用随取, 检查片段占用.", OVERLAP),
           ("A+B+C", "q09_next_b", "同时先读两路首片", "compute_tile((k / 32)",
            "本版 HMMA 达到 {hm}, 仍有 {short} 短依赖, 单独重叠没有明显提速.",
            "同时提前读取两路可扩大独立指令窗口, 也会增加同时存活的片段. 相比 A+B 没有额外收益.",
            "换槽后提前读两路首片再发下一块. 编译产物另有 LTC128B 提示, 收益不能只归给 B 先读.", OVERLAP),
       ])

CANDIDATES["p14_pingpong"] = (
    "提前搬运下一块", "load_tile(k, (k / 32)",
    "共享空间已达到 {smem} KiB/CTA, 长依赖占 {long}, 明显高于短依赖的 {short}.",
    "另一槽空闲时可以先写入下一块, 当前块的计算与异步搬运执行在不同路径上.",
    "先提交下一槽, 再算当前槽. 换槽前 wait_group 0 并同步, 循环后排空. 代价是额外调度和同步等待.",
    ("long", "short", "barrier", "hm"),
)

lesson("p14_pingpong", "双槽重叠搬运",
       "在计算当前槽时写下一槽. 长依赖占比大幅下降, 整核节时仍不足 1%.",
       ASYNC + "先等首槽就绪并同步. 稳态先发下一槽, 再从当前槽读片段计算, 等待完成并同步后交换. 最后算完余块.", 2,
       "长依赖只占 {long}, 短依赖升至 {short}. 从共享内存取首个 K16 片段后很快就要使用, 值得尝试提前读取.",
       "compute_tile((i + 1)",
       {"long": "计算与下一次全局搬运重叠", "short": "片段读取与使用仍紧邻", "barrier": "换槽同步的样本占比增加"},
       "等待点从发出搬运后移至计算结束, 需要双槽隔离读写. 节时 {gain}, 未达到当前主测门槛.",
       "两项计时都过线. A 的短依赖占比下降更多, 即便驻留率降低, 整核仍比只先读 B 更快.",
       timing="本页计时和 G 均来自 finalL (extra), 14 和 15 及两个候选各自以同一批日志核对.",
       fragments=("CP_ASYNC_WAIT_GROUP", "load_tile(", "compute_tile(", "for (int i = STAGES", "__syncthreads", "for (int k ="))

CANDIDATES.update({
    "p15_next_a": (
        "提前取 A 首片", "LDMATRIX_X4(ra",
        "短依赖占 {short}, 长依赖仅 {long}, HMMA 为稠密持续峰值的 {hm}.",
        "每个 K32 的首个 A 片段要等 ldmatrix.x4 完成. 提前加载可让后续搬运发射与片段等待重叠.",
        "换槽同步后先读 A 的首个 K16 片段, 再发下一槽的搬运. 代价是延长寄存器生存期.",
        ("short", "hm", "reg", "occupancy")),
    "q12_only_b": (
        "只提前取 B 首片", "LDMATRIX_X2_T(rb",
        "短依赖占 {short}, 每调度器平均仅 {eligible} 个 warp 可发射. 当前 B 的转置加载也紧邻 MMA.",
        "B 每片寄存器数比 A 少, 提前加载可能以更低的资源开销换取供数改善.",
        "只把 B 的第一个 K16 片段移到换槽同步后, A 保持原序. 观察寄存器压力与矩阵发射.",
        ("short", "hm", "reg", "occupancy")),
})

lesson("p15_next_a", "双槽重叠与 A 首片预取",
       "双槽让下一块搬运与当前块计算重叠, 换槽后先取 A 首片. 共享内存翻倍, 驻留率降低.",
       ASYNC + "等待完成并同步后先用 ldmatrix 取 A 首片, 再发下一槽搬运, 随用随取 B. 换槽前排空在途组.", 2,
       "HMMA 已达到持续峰值的 {hm}. 余下空间有限, 先用反向消融确认重叠和片段加载的作用, 再看增加流水深度是否值得.",
       "read_a(0, 0)",
       {"smem": "双槽避免覆盖在用数据", "long": "提前搬运下一块", "short": "首片预取后仍有短依赖", "hm": "矩阵路径供数改善", "occupancy": "驻留率降低"},
       "三项合计节时 {gain}. 只启用双槽或再加重叠都慢于 dual_async. 关闭重叠的 q06 与改为先取 B 的 q12 见 [dual_async 的组合实测](dual_async.md).",
       "五项均未达标. D 改善缓存复用却几乎没有节时. 扩展单项和组合另见本轮重选.",
       fragments=("constexpr int STAGES", "read_a(0, 0)", "load_tile(i * 32, i % STAGES)", "compute_tile((i + 1)", "CP_ASYNC_WAIT_GROUP(0)", "read_a((i + 2)", "load_tile(k, 0)", "compute_tile(0)"),
       timing="本步 G 使用 finalL (extra) 中的 dual_async 和 next_a, dual_async 的耗时列来自 cleanL. 历史对照保留在实验记录中. 下方重选另用 single 和 combo 同卡配对.",
       dependency="F 为将稳态等待放宽到 wait_group 1. 双槽只有一个待完成的组, 直接放宽可能过早读取. 因而与 B 的三槽一起检验.",
       combos=[("B+F", "q08_wait1", "三槽并允许一组在途", "CP_ASYNC_WAIT_GROUP(0)",
                "本版长依赖占 {long}, 屏障占 {barrier}. B 增加缓冲却仍要求所有组完成.",
                "三槽可保留最新的一组在途, 同时保证更早的消费槽就绪. [q08 的直接基线](../../experiments/report/controls/q07_slots3.md)是 q07_slots3, 相对它的改善未能抵消三槽开销.",
                "改为三槽并在稳态等待至多一组未完成, 尾段仍排空. 下表直接比较 next_a 和 q08, 两组输入均回退.", ("smem", "long", "barrier", "hm"))])

CANDIDATES.update({
    "q06_no_overlap": (
        "关闭提前搬运", "load_tile(i * 32",
        "长依赖仅占 {long}, 换槽屏障占 {barrier}. 需验证较低的长依赖是否依赖跨块重叠.",
        "串行执行能简化调度, 但会暴露等待全局数据的延迟.",
        "保留双槽与 A 首片先读, 只取消提前搬下一块. 检查屏障占比降低时长依赖是否反弹.",
        ("long", "barrier", "hm", "reg")),
    "q07_slots3": (
        "增加第三槽", "constexpr int STAGES",
        "屏障占 {barrier}, 每 CTA 使用 {smem} KiB, 长依赖只有 {long}.",
        "多预装一块可能增加在途请求, 但严格等待会限制可重叠的范围.",
        "轮转三个槽, 仍然等待所有提交组. 新增一个 K32 的存储和序言开销.",
        ("smem", "reg", "long", "hm")),
    "q09_next_b": (
        "再提前读取 B 首片", "read_b(stage, p, rb)",
        "短依赖占 {short}, 每线程已用 {reg} 个寄存器, B 仍在算前读取.",
        "若转置加载仍导致 MMA 等待, 提前读取 B 可增加指令间距. 两路片段同时存活可能增加寄存器压力.",
        "换槽后依次先取 A 和 B 首片再发下一块. 新产物还带 LTC128B 提示, 不能把变化全归给预取.",
        ("short", "long", "reg", "hm")),
    "q10_stripe": (
        "把网格按 N 分条", "const int row",
        "L2 命中率为 {l2}, DRAM 读取量 {read} GB, 高于 A 和 B 各读一次所需的约 0.201 GB.",
        "缩短 B 的复用距离可能减少显存取数, 但接近饱和的矩阵管线未必再获益.",
        "每次覆盖 N 方向 2048 列再换条带. 观察 L2 复用与 SM 负载差异.",
        ("l2", "read", "spread", "hm")),
    "q11_scalar_b": (
        "恢复手动拼装 B", "LDMATRIX_X2_T(rb",
        "普通共享读为 {shared}, 驻留率为 {occupancy}, 每线程用 {reg} 个寄存器.",
        "改回标量加载有可能减少同时存活的寄存器, 也可能破坏矩阵供数.",
        "保留双槽和 A 首片预取, 仅移除 B 转置片段指令. 检查多出的普通共享访问及短依赖.",
        ("shared", "short", "occupancy", "hm")),
})

# The standalone driver uses CUDA and named PTX primitives. All quantitative
# conclusions are computed from the same build as the reports.
DENSE_FRAGMENTS = ("constexpr int BM =", "constexpr int Stages =", "ConsumerUnroll =",
                   "const unsigned src =", "dst[((k / 8)", "dst[n * K", "HMMA16816(reg",
                   "WGMMA_M64N64K16_F16F16F16(reg", "WGMMA_COMMIT_GROUP();", "mma.issue(",
                   "for (unsigned tile =", "while (scheduler.next())", "unsigned tile = scheduler.",
                   "LD_ACQUIRE_GPU(state", "atomicAdd(", "if (scheduler.rank == 0)")
SQUARE = "256 个线程搬运和计算, 每 K32 每线程各搬 2 个 A 和 B 的 16 B 向量. 8 个 warp 排成 2x4, 每 warp 计算 64x32, 每线程累加 64 个 FP16 元素."
PERSIST = "156 个常驻 CTA 处理 2048 个输出块, 每个负责 13 或 14 块. "
WIDE = "128 个线程搬运和计算. 每 K32 每线程搬 2 个 A 和 8 个 B 的 16 B 向量, 每线程累加 128 个 FP16 元素. "
WG = WIDE + "4 个 warp 组成一个 warpgroup, 用共享内存描述符共同发射. 每 K32 沿 N 切 4 段, 沿 K 做 2 步, 共 8 条 WGMMA."
MMA_LOAD = " cp.async.cg 提交后等待所需的组并做 CTA 同步, 再以 ldmatrix.x4 和 x2 取 A 和 B 供 HMMA16816 使用."

LESSONS["m00_base"] = dict(
    title="切换到预排 B 的 MMA (回退)", summary="相对 next_a 回退. 未通过性能准入, 归档为失败实验.",
    work="每个 CTA 负责一个输出块. " + SQUARE + MMA_LOAD,
    cta="128x128x32", warp="64x32x32", stages=2, anchor="const unsigned src =",
    excerpts=(
        ("计时外预排 B", (), ("dst[n * K + k]",)),
        ("计时内取 B", ("const half *ld_gmem_B =", "CP_ASYNC_CA(uint32_t(__cvta_generic_to_shared(st_smem_B))"),
         ("const unsigned src =", "CP_ASYNC_CG(addr, reinterpret_cast<const int4 *>(B)")),
        ("B 片段", ("LDMATRIX_X2_T(rb",), ("LDMATRIX_X2(b[j]",)),
        ("输出", ("*reinterpret_cast<uint32_t *>(C + st_gmem_C)",), ("half2 factor = weights", "*dest = val;"))),
    changes={"readsec": "B 改为按列连续存放, 相邻 lane 跨列取数",
             "ca": "原先两路 cp.async.ca 允许经过 L1", "cg": "本版用 cp.async.cg 绕过 L1",
             "smem": "两级流水之外增加独立写回区和通道系数区",
             "long": "长依赖等待在全部 PC 样本中的占比上升", "hm": "整核 HMMA 利用率下降"},
    takeaway="整步节时 {gain}. B 从行主序 [K,N] 改成预排 [N,K], 读取同一 K8 的相邻列相隔 16 KiB. "
             "B 从转置片段加载转为普通 x2, 写回从直接存储改为经过共享内存和单位通道缩放. "
             "读扇区与长依赖同时增加, 与取数压力上升一致. 多处实现同时变化, 不能把回退归给其中某一项.")

LESSONS["m01_flat"] = dict(
    title="B 按 K8 分组", summary="预排与读址同时切换, 每个线程仍读 16 B.",
    work="每个 CTA 负责一个输出块. " + SQUARE + MMA_LOAD,
    cta="128x128x32", warp="64x32x32", stages=2, anchor="const unsigned src =",
    excerpts=(("计时外预排 B", ("dst[n * K + k]",), ("dst[((k / 8)",)),
              ("计时内取 B", ("const unsigned src =",), ("const unsigned src =",))),
    changes={'read': '观察缓存之后的实际流量', 'readsec': '同一 K8 的相邻列连续', 'reg': '检查新取址的资源代价'}, takeaway="只计 GEMM 节时 {gain}. 需要在计时外先打包 B.")

LESSONS["m02_ring"] = dict(
    title="三级流水", summary="为下一块多保留一级缓冲.",
    work="每个 CTA 负责一个输出块. " + SQUARE + MMA_LOAD,
    cta="128x128x32", warp="64x32x32", stages=3, anchor="Stages =", fragments=DENSE_FRAGMENTS,
    changes={'barrier': '检查同步开销', 'hm': '检查搬运与计算的重合', 'smem': '额外一个 K32 的 A/B 槽'}, takeaway="相对直接基线节时 {gain}. 增加缓冲也提高了单 CTA 的资源需求.")

LESSONS["m03_unroll"] = dict(
    title="B 分组预排, 三级流水与消费展开", summary="B 每 8 个 K 相邻存放, 异步搬运用三级环形缓冲, 消费循环展开三次.",
    work="每个 CTA 负责一个输出块. " + SQUARE + MMA_LOAD,
    cta="128x128x32", warp="64x32x32", stages=3, anchor="ConsumerUnroll =", fragments=DENSE_FRAGMENTS,
    changes={'hm': '检查整核计算利用率', 'readsec': '换布局后检查读扇区', 'reg': '更多活跃值会占用寄存器', 'smem': '三级流水多占一个槽', '指令': '展开后减少动态索引'}, takeaway="三项合计节时 {gain}. 该值来自两端直接配对, 不能只归给展开.")

LESSONS["m04_persistent"] = dict(
    title="常驻网格", summary="用固定数量 CTA 循环领取输出块.",
    work=PERSIST + SQUARE + MMA_LOAD,
    cta="128x128x32", warp="64x32x32", stages=3, anchor="Grid =", fragments=DENSE_FRAGMENTS,
    changes={'occupancy': '检查活跃 warp 比例', 'spread': '检查尾波不均衡'}, takeaway="节时 {gain}. 重用 CTA 后仍有最后 20 个输出块单独排尾.")

LESSONS["m05_cta"] = dict(
    title="将 CTA 改为 64x256", summary="保持面积, 把更多复用留给 A.",
    work=PERSIST + "256 个线程各搬 1 个 A 和 4 个 B 的 16 B 向量. 8 个 warp 沿 N 排开, 各算 64x32." + MMA_LOAD,
    cta="64x256x32", warp="64x32x32", stages=3, anchor="constexpr int BM =", fragments=DENSE_FRAGMENTS,
    changes={'hm': '检查搬运对矩阵管线的影响', 'readsec': '观察 B 的额外读取', 'smem': '更宽的 B 面板增加空间'}, takeaway="节时 {gain}. 单独改 CTA 形状会改变 A 和 B 的复用范围.")

LESSONS["m06_warp"] = dict(
    title="每 warp 负责 64x64", summary="同一 CTA 改由四个 warp 完成.",
    work=PERSIST + WIDE + "4 个 warp 沿 N 排开, 各算 64x64." + MMA_LOAD,
    cta="64x256x32", warp="64x64x32", stages=3, anchor="constexpr int BM =", fragments=DENSE_FRAGMENTS,
    changes={'occupancy': '每 CTA 的线程数减半', 'reg': '每个线程持有更多累加值', '指令': '检查重复搬运与计算'}, takeaway="节时 {gain}. 寄存器压力增大, 为四个 warp 的协同发射准备分工.")

LESSONS["wgmma_wide"] = dict(
    title="宽 CTA, 宽 warp 与 WGMMA SS", summary="扩大 CTA 与 warp 的 N 维, 四个 warp 共同发射 WGMMA SS.",
    work="2048 个 CTA 各算一个输出块. " + WG,
    cta="64x256x32", warp="64x64x32", stages=3, anchor="WGMMA_M64", fragments=DENSE_FRAGMENTS,
    changes={'barrier': '检查协作同步代价', 'hm': '移除 warp 级矩阵指令', 'reg': '分块和累加器布局共同影响资源', 'wg': '两个输入均由共享内存描述符指定'}, takeaway="三项合计节时 {gain}. HMMA 与 HGMMA 使用不同的峰值分母.")

LESSONS["m07_ss"] = dict(
    title="常驻网格", summary="保持 WGMMA 和宽分块, 改为 156 个常驻 CTA.",
    work=PERSIST + WG,
    cta="64x256x32", warp="64x64x32", stages=3, anchor="Grid =", fragments=DENSE_FRAGMENTS,
    changes={'occupancy': '检查常驻资源代价', 'spread': '检查各 SM 的结束时间差异', 'wg': '整核矩阵管线利用率'}, takeaway="只改网格节时 {gain}. 每个 CTA 仍可能比其他 CTA 多处理一块.")

LESSONS["m08_stream"] = dict(
    title="Stream-K 分摊尾波", summary="只拆最后 20 个输出块, 由不同 CTA 分担 K 区间.",
    work="156 个 CTA 先处理 13 轮整块任务, 再沿 K 分担余下 20 块. " + WG,
    cta="64x256x32", warp="64x64x32", stages=3, anchor="while (scheduler.next())", fragments=DENSE_FRAGMENTS,
    changes={'atom': '原子累加带来额外归约流量', 'reg': '检查调度状态带来的资源变化', 'spread': '检查尾波是否更加均衡', 'wg': '整核矩阵管线利用率, 无分阶段计数'}, takeaway="节时 {gain}. 整核活跃周期极差缩小, 与尾波更均衡的解释一致. 代价是锁同步和归约顺序改变.")

CANDIDATES["m01_flat"] = (
    "按 8 个 K 元素预排 B", "const unsigned src =",
    "全局读 {readsec} 百万扇区, 绕过 L1 的 LDGSTS 为 {cg} 百万条. 一个 warp 满载 32 个 16 B 向量时理想连续读取只需 16 个扇区.",
    "相邻 lane 读不同列却处在相同 K 分组. 按 N 行 K 列预排使这些向量相距过远, 有效载荷可能只占扇区的一半.",
    "需额外准备权重, 也要检查 L2 复用是否降低.",
    ("readsec", "read", "l2", "long"),
)

CANDIDATES["m02_ring"] = (
    "将两级流水加深到三级", "constexpr int Stages =",
    "动态共享内存已用 {smem} KiB/CTA, 屏障占 {barrier}, 长依赖占 {long}.",
    "改成三级后可以在消费当前块的过程中发出后续加载. 若现有流水已隐藏全局延迟, 更深的缓冲未必值得.",
    "将级数从 2 改为 3, 保持消费端展开系数为 1. 核对多占一个 K32 槽对驻留率与屏障的影响.",
    ("smem", "occupancy", "long", "barrier", "hm"),
)

CANDIDATES["m03_unroll"] = (
    "展开三级消费循环", "ConsumerUnroll =",
    "HMMA 达到 {hm}, 长依赖仅占 {long}, 动态 warp 指令仍有 {指令} 百万条.",
    "三级循环每次传入不同 stage_id, 若编译器不能静态确定槽号, 会保留部分索引和分支开销.",
    "将消费端展开系数改为 3, 保持生产端不变. 核对动态指令是否减少, 同时检查代码膨胀与寄存器压力.",
    ("指令", "reg", "occupancy", "hm"),
)

CANDIDATES["m04_persistent"] = (
    "改成 156 个常驻 CTA", "Grid =",
    "2048 个 CTA 分给 78 个 SM, SM 活跃周期极差为 {spread}, 动态 warp 指令有 {指令} 百万条.",
    "固定网格使一个 CTA 能处理多个输出块, 有机会摊薄启动和初始化开销. 2048 除以 156 仍余 20 块.",
    "将 Grid 从 2048 改到 156, 复用现有调度循环. 检查资源驻留率和最后一轮的不均衡.",
    ("指令", "spread", "read", "occupancy"),
)

CANDIDATES["m05_cta"] = (
    "保持面积, 将 CTA 改为 64x256", "constexpr int BM =",
    "DRAM 读取为 {read} GB, L2 命中率为 {l2}. 当前 128x128 块沿 M 和 N 的复用范围相同.",
    "把 N 加倍可让更多列共享 A, 但 M 减半使每个 B 只服务一半的行数. K32 两输入的总搬运量可能增加.",
    "把 8 个 warp 从 2x4 排到 1x8, 保留 warp N32. 核对读扇区与共享空间是否抵消复用收益.",
    ("readsec", "read", "smem", "hm"),
)

WGMMA_OPTION = (
    "WGMMA SS 与组内写回", "HMMA16816(reg",
    "本版 HMMA 达到稠密持续峰值的 {hm}, 计算管线限流占 {math}, 动态 warp 指令有 {指令} 百万条.",
    "当前路径已接近峰值. N 方向的 warp 数为 4 的倍数, 可以组成 warpgroup, 用共享描述符代替手动送入 A/B 寄存器片段.",
    "保留当前 CTA 形状, warp N32 和 156 个常驻 CTA, 改为 WGMMA SS 并同步切换组内写回屏障. 检查协作等待和资源压力.",
    ("hm", "wg", "reg", "barrier", "指令"),
)

CANDIDATES["m06_warp"] = (
    "warp N 从 32 扩为 64", "constexpr int BM =",
    "本版 8 个 warp 沿 N 排开, 屏障占 {barrier}, 每线程用 {reg} 个寄存器.",
    "让每个 warp 负责两倍列数可减少重复取 A 的工作. CTA 输出总量固定, 所需 warp 数随之减半.",
    "同时将计算和搬运线程从 256 减至 128, 保持覆盖完整. 每线程累加器翻倍, 可能压低驻留率.",
    ("指令", "barrier", "reg", "occupancy", "hm"),
)

CANDIDATES["m07_ss"] = (
    "切换到 WGMMA SS", "HMMA16816(reg",
    "每线程 {reg} 个寄存器, 实测 Occupancy 仅 {occupancy}. 同时 HMMA 已达稠密路径持续峰值的 {hm}.",
    "每个 warp 独立持有片段, 缩短循环的余量有限. 4 个 warp 可协作从共享内存读取 A/B, 减少中间片段并切换到更高峰值的指令路径.",
    "用共享描述符和 m64n64k16 取代寄存器输入 MMA, 匹配提交等待与写回布局. 代价是 warpgroup 必须协同发射.",
    ("hm", "wg", "reg", "occupancy", "barrier"),
)

CANDIDATES.update({
    "m08_stream": (
        "Stream-K 分摊尾波", "for (unsigned tile =",
        "SM 活跃周期极差为 {spread}, 全局原子与归约扇区为 {atom}. HGMMA 已达持续峰值的 {wg}.",
        "13 轮整块任务后还有 20 块, 只有约八分之一的 CTA 继续算. 可以沿 K 拆分这些块, 让空闲 CTA 分担.",
        "只对尾部切 K, 写出首段后用 half2 原子累加其他部分和, 完成后复位锁. 代价是归约流量和求和顺序变化.",
        ("spread", "wg", "atom", "reg")),
    "c01_no_grid": (
        "取消常驻网格", "Grid =",
        "每个 CTA 依次负责 13 或 14 个输出块, SM 活跃周期极差为 {spread}, 动态 warp 指令有 {指令} 百万条.",
        "每个输出块独立领取可交给硬件分派, 但需要重复初始化, 最后一波仍然可能不满.",
        "把网格改回 2048 个 CTA, 保持 WGMMA 路径不变. 比较尾部差异和发射开销.",
        ("spread", "指令", "wg", "occupancy")),
    "c02_no_wide": (
        "缩小 warp N 到 32", "WN = 64",
        "每线程使用 {reg} 个寄存器, Occupancy 为 {occupancy}. HGMMA 利用率已达 {wg}.",
        "增加协作线程可减少每线程累加值, 但矩阵管线接近饱和时, 更高的驻留率未必转化为收益.",
        "保持 64x256 的 CTA, 将线程数翻倍至 256, 组成两个 warpgroup. 检查寄存器与屏障等待.",
        ("reg", "occupancy", "barrier", "wg")),
})

CANDIDATES.update({
    "c04_reuse": (
        "复用写回缓冲", "OutputOffset =",
        "每 CTA 动态共享内存为 {smem} KiB, 实测 Occupancy 为 {occupancy}. 写回与主循环各有独立空间.",
        "主循环结束后 A/B 槽可以让给写回, 但寄存器或网格大小也可能限制驻留率.",
        "让写回区复用主循环存储. 必须确保所有异步读取已完成, 核对冲突和同步等待.",
        ("smem", "occupancy", "conflict", "barrier")),
    "c05_no_flat": (
        "恢复 N 行 K 列的连续权重", "const unsigned src =",
        "全局读共 {readsec} 百万扇区, 长依赖占 {long}. 每个线程读取 16 B 对齐的 B 向量.",
        "恢复按列连续的 K 数据能简化部分上游布局, 但同一 warp 的相邻列会跨大步长取数.",
        "改回列号优先的地址, 同时调整计时外 pack_b. 检查全局读扇区和长依赖, 不把预排耗时计入收益.",
        ("readsec", "long", "l2", "wg")),
    "c06_no_unroll": (
        "关闭消费端展开", "ConsumerUnroll =",
        "动态 warp 指令为 {指令} 百万条, 寄存器为 {reg} 个/线程. 三级循环目前完全展开.",
        "Stream-K 分片长度不同, 展开后的尾段可能有额外控制成本. 关闭展开则需要动态选择阶段.",
        "将消费端展开系数改回 1, 观察指令数和寄存器是否反而增加.",
        ("指令", "reg", "spread", "wg")),
    "c07_advance": (
        "改用 B 滚动指针", "const unsigned src =",
        "ALU 活跃占持续峰值的 {alu}, 每个 K32 都重新构造 B 的取址坐标.",
        "跨 K 块的地址增量固定, 滚动指针可能减少整数运算, 但会引入跨迭代依赖.",
        "在每段开头计算基址, 每步按 K32 递增, 分片起点重新定位. 检查 ALU 活跃度和寄存器成本.",
        ("指令", "alu", "reg", "barrier")),
    "c08_permute": (
        "置换 B 的共享列序", "unsigned addr = dst + BM",
        "共享读冲突有 {conflict} 百万次, 共享写冲突为 {wconf} 百万次. 当前 B 保持线性列序.",
        "置换列可能让相邻线程落入不同 bank, 代价是写回和列缩放也要匹配相同映射.",
        "开启 B 列置换并补齐逆映射. 对照共享冲突以及地址计算增加的指令与寄存器.",
        ("conflict", "wconf", "指令", "reg")),
    "c09_raster": (
        "沿 M 每 36 块分组", "unsigned tile = scheduler.tile",
        "L2 命中率为 {l2}, DRAM 读取 {read} GB, 大于 A/B 各读一次的约 0.201 GB.",
        "把复用 B 的 M 向块安排得更近有助于缓存复用, 但 HGMMA 已接近峰值, 未必缩短整核耗时.",
        "把分组从 1 改成 36, 保持 Stream-K. 除 L2 外还要看尾部负载是否恶化.",
        ("l2", "read", "spread", "wg")),
})

NATIVE_WORK = ("256 线程按 16 B 搬运 A/B, cp.async 提交后等待并在 CTA 内同步. "
               "两个 warpgroup 沿 M 各算 64 行, 每个 K32 发两条 K16 WGMMA SS. "
               "等待组完成后复用共享槽. 每 warp 写 16 行, 每线程持有 32 对 FP16. ")
NATIVE_TILE = dict(cta="128x128x32", warp="16x128 输出片段", stages=2)
LESSONS["wgmma_panel"] = dict(
    **NATIVE_TILE, title="B 共享面板与 WGMMA SS", summary="保持行主序输入. 用共享描述符取代显式片段加载.",
    work=NATIVE_WORK + "一个 CTA 负责一个输出块.", anchor="auto offset_b",
    excerpts=[("B 共享布局", ["constexpr int LDB"], ["return (n / 64)"]),
              ("取数与计算", ["LDMATRIX_X2_T(rb", "HMMA16816(acc"], ["uint64_t desc_B =", "WGMMA_M64N128K16_F16F16F16(acc"]),
              ("等待", [], ["WGMMA_WAIT_GROUP(0);"])],
    changes={"hm": "原 warp MMA 路径退出", "wg": "整核走 warpgroup 指令, 两条路径的峰值不同",
             "指令": "省去独立的片段加载和多次小 MMA", "reg": "A/B 不再显式持有寄存器片段",
             "barrier": "协作同步占等待样本的比例增加"},
    takeaway="两项合用节时 {gain}. 指令量下降, 代价是发射和等待必须由整个 warpgroup 协作.")
LESSONS["grid_312"] = dict(
    **NATIVE_TILE, title="312 个常驻 CTA", summary="用固定网格轮流处理输出块, 缩小 SM 间工作量差异.",
    work=NATIVE_WORK + "每 CTA 按网格步长处理 6 或 7 个完整块.", anchor="tile += gridDim.x",
    excerpts=[("领取输出块", ["const int row = blockIdx.y"], ["tile += gridDim.x", "const int row = tile"]),
              ("启动配置", ["dim3 grid(Stripe"], ["dim3 grid(312)"])],
    changes={"spread": "同一 CTA 继续领取输出块", "wg": "整核管线利用率上升",
             "reg": "额外保留块索引", "指令": "循环和同步增加指令"},
    takeaway="单改调度节时 {gain}. 2048 个块无法等分给 312 个 CTA, 尾轮仍有 176 块.")
LESSONS["stream_64"] = dict(
    **NATIVE_TILE, title="尾波切分与寄存器预算", summary="只拆最后 176 块, 以 64 个寄存器维持驻留.",
    work=NATIVE_WORK + "前六轮每 CTA 独立写回. 尾波按 145 个 K32 为一段分配, 跨块时分别处理. "
    "各片写出 partials, CTA 同步后线程 0 用 GPU 范围 acq_rel 原子计数. 末到 CTA 按片序归约并覆盖写回. "
    "工作区共 17,302,208 B, 分配与初始清零在计时外, 部分和、复位和归约在计时内.",
    anchor="constexpr int Grid = 312",
    excerpts=[("驻留约束", ["__launch_bounds__"], ["__launch_bounds__"]),
              ("任务粒度", ["tile += gridDim.x"], ["constexpr int Tail", "const int count = split"]),
              ("末到归约", [], ["ARRIVE_LAST(old, counts", "if (parts == 3)"])],
    changes={"reg": "限制编译器的寄存器预算, 无 spill", "spread": "减小尾波的负载差异",
             "wg": "整次 launch 的管线利用率", "long": "分片写出和读回增加长依赖"},
    takeaway="两项共同节时 {gain}. 计数覆盖整个 launch, 与尾波更均衡的解释一致. FP16 分段加法改变舍入次序.")
