"""Selection-only experiments, based on frozen ak2 and ay3 sources."""

from pathlib import Path
from difflib import unified_diff
import json
import re

root = Path(__file__).resolve().parents[1]
src = root / "src"
base = (src / "ak2.cu").read_text()
items = {}
texts = {"ak2": base}


def save(n, parent, s, desc, title):
    old = texts[parent]
    assert s != old
    if n.startswith("c"):
        # Only the register selection body and its caller can change.
        def fixed(code):
            return (
                code[: code.index("struct TopKRegister :")],
                code[
                    code.index("struct TopKStreaming") : code.index(
                        "    const auto center = rem + seq_len/2;"
                    )
                ],
                code[code.index("    Streaming::forward<kPDL, kExactLowIdx>") :],
            )

        assert fixed(s) == fixed(texts["b32"])
    else:
        assert (
            s[: s.index("struct TopKStreaming")]
            == base[: base.index("struct TopKStreaming")]
        )
        assert (
            s[
                s.index(
                    "    // Phase 3: Collect candidates.",
                    s.index("struct TopKStreaming"),
                ) :
            ]
            == base[
                base.index(
                    "    // Phase 3: Collect candidates.",
                    base.index("struct TopKStreaming"),
                ) :
            ]
        )
    texts[n] = s
    items[n] = dict(parent=parent, change=title)
    header = s.splitlines(keepends=True)[:3]
    body = s[len("".join(header)) :]
    (src / (n + ".cu")).write_text(
        header[0].replace("ak2.cu", n + ".cu")
        + header[1]
        + f"// {n} | {parent}: {desc}\n"
        + body
    )
    (root / "patches" / (parent + "-" + n + ".diff")).write_text(
        "".join(
            unified_diff(
                old.splitlines(True),
                s.splitlines(True),
                "a/" + parent + ".cu",
                "b/" + parent + ".cu",
            )
        )
    )


def track(s, mode):
    a = s.index(
        "      for_each_input",
        s.index("    } else if (track) {", s.index("struct TopKStreaming")),
    )
    b = s.index("      });", a) + len("      });\n")
    orig = s[a:b]
    callback = orig[orig.index("[&]") : orig.rindex("});") + 1]
    setup = "      const auto visit = " + callback + ";\n"
    shape = """      const auto full = problem.seq_len / kVecSize;
      const auto tail = full * kVecSize;
      uint32_t vi = tx;
"""
    loop = """      vec_t next;
      if (vi < full) next.load(problem.in, vi);
      while (vi < full) {
        const auto cur = next;
        const auto start = vi * kVecSize;
        vi += kBlockSize;
        if (vi < full) next.load(problem.in, vi);
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) visit(cur[j], start + j);
      }
"""
    end = """      if (tx < problem.seq_len - tail) visit(problem.in[tail + tx], tail + tx);
"""
    if mode == "same":
        loop = loop.replace(
            "#pragma unroll",
            """        const auto ref = __float_as_uint(sample);
        const auto diff = (__float_as_uint(cur[0]) ^ ref) | (__float_as_uint(cur[1]) ^ ref) |
                          (__float_as_uint(cur[2]) ^ ref) | (__float_as_uint(cur[3]) ^ ref);
        if (!diff && start >= left_skip) { hits += kVecSize; continue; }
#pragma unroll""",
        )
    elif mode == "ahead":
        loop = (
            loop.replace("vec_t next;", "vec_t next, ahead;")
            .replace(
                "      while (vi < full)",
                """      if (vi + kBlockSize < full) ahead.load(problem.in, vi + kBlockSize);
      while (vi < full)""",
            )
            .replace(
                "        if (vi < full) next.load(problem.in, vi);",
                """        if (vi < full) next = ahead;
        if (vi + kBlockSize < full) ahead.load(problem.in, vi + kBlockSize);""",
            )
        )
    elif mode == "unroll":
        loop = loop.replace(
            "      while (vi < full)", "#pragma unroll 2\n      while (vi < full)"
        )
    elif mode == "count":
        # Each lane knows how many aligned vector and scalar slots it owns.
        setup = """      const uint32_t full_count = problem.seq_len / kVecSize;
      hits = ((full_count + kBlockSize - tx - 1) / kBlockSize) * kVecSize
             + (tx < problem.seq_len % kVecSize) - (tx == 0 ? left_skip : 0);
""" + setup.replace(
            "if (bin == hot) ++hits;\n          else stash(bin,idx);",
            "if (bin != hot) { --hits; stash(bin,idx); }",
        ).replace("} else ++hits;", "}")
        return (
            s[:a]
            + setup
            + """      for_each_input(problem.in, problem.seq_len, visit);
"""
            + s[b:]
        )
    elif mode == "warp":
        return s[:b] + s[b:].replace(
            "      if (hits) atomicAdd(&smem->histogram[hot], hits);",
            """      const auto total = warp::reduce_sum(hits);
      if (tx % kWarpSize == 0 && total) atomicAdd(&smem->histogram[hot], total);""",
            1,
        )
    else:
        raise ValueError(mode)
    return s[:a] + setup + shape + loop + end + s[b:]


for n, mode, title in [
    ("b01", "same", "单热点路径先判整向量原始位相同"),
    ("b02", "ahead", "单热点路径预取距离从一个向量增至两个"),
    ("b03", "unroll", "单热点向量循环展开两次"),
    ("b04", "count", "由每线程有效项数减非热桶项数"),
    ("b05", "warp", "单热点计数按 32 个线程归约再回写"),
]:
    save(n, "ak2", track(base, mode), mode, title)


def probe(s, mode):
    old = "__float_as_uint(problem.in[mid+1])"
    if mode == "prefetch":
        s = s.replace(
            "    const auto value = problem.in[idx];",
            """    const auto value = problem.in[idx];
    const auto neighbor = problem.in[idx+1];""",
            1,
        )
        s = s.replace(old, "__float_as_uint(__shfl(neighbor,anchor,64))", 1)
    elif mode == "neighbor":
        # Avoid all additional reads except at a group boundary.
        s = s.replace(
            "    const bool equal = min(n1,n2)",
            """    const auto adjacent = __shfl(value,(anchor+1)&63,64);
    const auto neighbor = (anchor & 7) == 7 ? problem.in[mid+1] : adjacent;
    const bool equal = min(n1,n2)""",
            1,
        ).replace(old, "__float_as_uint(neighbor)", 1)
    elif mode == "pair":
        s = s.replace(old, "__float_as_uint(__shfl(value,anchor^1,64))", 1)
    elif mode == "vote":
        # Each physical wave contains two identical 32-lane probe sets.
        a = s.index("    const auto primary = __shfl(key,8,64);")
        b = s.index("    const auto other = ", a)
        s = (
            s[:a]
            + """    const auto primary = __shfl(key,8,32);
    const auto votes = uint32_t(__ballot(primary == key));
    const auto second_lane = __ffs((~votes) | (1u<<31))-1;
    const auto secondary = __shfl(key,second_lane,32);
    const auto n1 = 2*__popc(votes);
    const auto n2 = 2*__popc(uint32_t(__ballot(key == secondary && secondary != primary)));
    const auto anchor = n1 >= n2 ? 8 : second_lane;
"""
            + s[b:]
        )
    elif mode == "lo":
        s = s.replace(
            "    const auto mid = __shfl(idx,anchor,64);",
            "    const auto mid = left_skip + (2*((anchor%32)/8)+1)*pitch + anchor%8;",
            1,
        )
    else:
        raise ValueError(mode)
    return s


for n, mode, title in [
    ("b06", "prefetch", "先读每个样本的右邻居，再按最终选中的位置广播"),
    ("b07", "neighbor", "从已有样本广播右邻居，仅组尾另读一次"),
    ("b08", "pair", "取同组相邻样本进行原始位复核"),
    ("b09", "vote", "重复的两组 32 点仅统计低 32 位票数"),
    ("b10", "lo", "根据采样位置公式重算锚点索引"),
]:
    save(n, "ak2", probe(base, mode), mode, title)


def deep(text, depth):
    start = text.index("      vec_t next, ahead;")
    stop = text.index("#pragma unroll", start)
    names = ["next", "ahead", "third", "fourth"][:depth]
    init = "      vec_t " + ", ".join(names) + ";\n"
    for i, name in enumerate(names):
        loc = (
            "vi"
            if i == 0
            else "vi + kBlockSize"
            if i == 1
            else f"vi + {i} * kBlockSize"
        )
        init += f"      if ({loc} < full) {name}.load(problem.in, {loc});\n"
    init += """      while (vi < full) {
        const auto cur = next;
        const auto start = vi * kVecSize;
        vi += kBlockSize;
"""
    for i, name in enumerate(names):
        loc = (
            "vi"
            if i == 0
            else "vi + kBlockSize"
            if i == 1
            else f"vi + {i} * kBlockSize"
        )
        stmt = (
            f"{name} = {names[i + 1]}"
            if i + 1 < depth
            else f"{name}.load(problem.in, {loc})"
        )
        init += f"        if ({loc} < full) {stmt};\n"
    return text[:start] + init + text[stop:]


two = texts["b02"]
assert deep(two, 2) == two
save("b11", "b02", deep(two, 3), "three prefetched vectors", "预取深度从 2 到 3")
save("b12", "b11", deep(two, 4), "four prefetched vectors", "预取深度从 3 到 4")
save(
    "b13",
    "b02",
    track(texts["b05"], "ahead"),
    "two ahead with wave reduction",
    "两级预取后加 32 线程归约",
)
saved = texts["b04"]
begin = "      const auto visit ="
save(
    "b14",
    "b02",
    two[: two.index(begin)]
    + saved[
        saved.index("      const uint32_t full_count") : saved.index(
            "      for_each_input(problem.in, problem.seq_len, visit);"
        )
    ]
    + two[two.index("      const auto full = problem.seq_len / kVecSize;") :],
    "two ahead with complement counting",
    "两级预取配合有效项减去非热桶数",
)
save(
    "b15",
    "b02",
    probe(two, "neighbor"),
    "two ahead with adjacent shuffle",
    "两级预取配合已有邻居广播",
)


def shorten(s, proof):
    # Never remove real winners. split and skip are physical multiples of 4.
    begin = s.index("    } else if (track) {", s.index("struct TopKStreaming"))
    end = s.index("    const bool complete = min(n1,n2)", begin)
    head = s[:begin]
    body = s[begin:end]
    tail = s[end:]
    if proof == "prefix":
        decl = "bool unsafe_prefix = false;"
        count = "if (idx-left_skip < problem.topk) unsafe_prefix |= !(val >= sample);"
        extra = "      const auto failed = __ballot(unsafe_prefix);"
        first = "(bounds[2]&2u) ? bounds[0]+problem.topk : max(bounds[0], left_skip+problem.topk)"
    else:
        decl = "uint32_t above_sample = 0;"
        count = "above_sample += val > sample;"
        if proof == "sum":
            body = body.replace("bounds[2]=0;", "bounds[2]=0; bounds[3]=0;")
            body = body.replace(
                "        lo = max(lo, __shfl_xor",
                "        above_sample += __shfl_xor(above_sample,m,64);\n        lo = max(lo, __shfl_xor",
            )
            extra = ""
            first = "bounds[0] + (bounds[3] >= problem.topk ? 0u : problem.topk)"
        elif proof == "all":
            extra = "      const auto failed = __ballot(above_sample * kBlockSize < problem.topk);"
            first = "bounds[0] + ((bounds[2]&2u) ? problem.topk : 0u)"
        else:
            raise ValueError(proof)
    head = head.replace(
        "    bool exclude=false;", "    bool exclude=false;\n    " + decl
    )
    body = body.replace(
        "          if (idx < mid) lo",
        "          " + count + "\n          if (idx < mid) lo",
        1,
    )
    old = "        if (excluded) atomicOr(bounds+2,1u);"
    if proof == "sum":
        body = body.replace(
            old, old + "\n        if (above_sample) atomicAdd(bounds+3,above_sample);"
        )
    else:
        body = body.replace(
            "      const auto excluded=__ballot(exclude);",
            extra + "\n      const auto excluded=__ballot(exclude);",
        )
        body = body.replace(
            old,
            """        const uint32_t flags=(excluded ? 1u:0u) | (failed ? 2u:0u);
        if (flags) atomicOr(bounds+2,flags);""",
        ).replace("if (!bounds[2] &&", "if (!(bounds[2]&1u) &&")
    body = body.replace(
        "        const uint32_t first = (bounds[0] + problem.topk + 3u) & ~3u;",
        f"""        // Only scores before the plateau or better than its value can replace the K retained copies.
        const uint32_t keep_end = {first};
        const uint32_t first = (keep_end + 3u) & ~3u;""",
    )
    assert "keep_end" in body and count in body
    return head + body + tail


for n, parent, proof, why in [
    ("b16", "ak2", "sum", "按整行严格高于平台值的项数证明能否删去全部对齐平台"),
    ("b17", "ak2", "all", "每线程至少有 K/1024 个严格较高项时删去对齐平台"),
    ("b18", "ak2", "prefix", "若最早 K 项均不低于平台，平台仅保留与前 K 项重叠部分"),
    ("b19", "b02", "sum", "双级预取加整行严格高分计数"),
    ("b20", "b02", "prefix", "双级预取加前 K 项下界证明"),
]:
    save(n, parent, shorten(texts[parent], proof), proof + " dominance proof", why)


def fold(s):
    s = s.replace(
        "          if (idx < mid) lo = max(lo, idx + 1);",
        """          // Keep every mismatch. Keep K subsequent entries for each lower
          // or unordered value. At the cut, the last K entries all dominate
          // or precede the discarded constant interval.
          if (idx < mid) lo = max(lo, idx + 1 + (val >= sample ? 0u : problem.topk));""",
    )
    return s.replace(
        "(bounds[0] + problem.topk + 3u)",
        "(max(bounds[0], left_skip + problem.topk) + 3u)",
    )


for v, p in [("b21", "b02"), ("b22", "b13")]:
    save(
        v,
        p,
        fold(texts[p]),
        "fold the dominance proof into the left bound",
        "此前低分之后保留 K 个位置，证明直接并入左边界",
    )


def fast(s):
    a = s.index("    } else if (track) {", s.index("struct TopKStreaming"))
    i = s.index("    if (find_threshold<kExactLowIdx>", a)
    j = s.index("      // find_threshold already", i)
    k = s.index("    const bool complete = min(n1,n2)", j)
    body = (
        s[a:i]
        .replace(
            "      const auto visit",
            "      uint32_t higher = 0;\n      const auto visit",
        )
        .replace(
            "          else stash(bin,idx);",
            "          else { higher += bin>hot; stash(bin,idx); }",
        )
        .replace(
            "    } else {\n      for_each_input",
            "      if (higher) atomicAdd(&smem->count_gt,higher);\n    } else {\n      for_each_input",
        )
    )
    assert "if (higher)" in body
    # A separate array keeps histogram reads valid until all waves pass the direct check.
    shortcut = """    const bool direct = kExactLowIdx && track && equal && !sparse_winners &&
                        smem->histogram[hot] > kMaxNumTie && smem->count_gt < problem.topk;
    if (direct && tx==0) {
      smem->threshold_bin=hot;
      smem->count_above=smem->count_gt;
      problem.out[0]=-2;
      problem.out[1]=(hot<<12)|(problem.topk-smem->count_gt);
    }
    if (direct || find_threshold<kExactLowIdx>(problem.topk, problem.seq_len - left_skip, smem, problem.out)) {
"""
    return (
        s[:a]
        + body
        + shortcut
        + s[j:k].replace(
            "auto* bounds = smem->histogram;", "auto* bounds = smem->warp_sum;"
        )
        + "    if (tx==0) smem->count_gt = 0;\n"
        + s[k:]
    )


for v, p in [("b23", "b20"), ("b24", "b21")]:
    save(
        v,
        p,
        fast(texts[p]),
        "prove the hot bin by counting higher bins",
        "累计更高粗桶，在热桶命中阈值并溢出时省去全桶前缀",
    )
save(
    "b25",
    "b13",
    shorten(texts["b13"], "prefix"),
    "prefix proof after reduction",
    "在两级预取和归约上加前 K 项下界证明",
)


# repair_small assumes K identical copies immediately before split.
# Keep the original split whenever compression would violate that invariant.
def guarded(s):
    line = s.index("        const uint32_t first = ", s.index("      auto* bounds = "))
    stop = s.index("        problem.out[2] = first", line)
    old = s[line:stop].replace("const uint32_t first =", "uint32_t first =")
    # For folded bounds with a shifted low index, fallback at lo+K still
    # leaves K copies because lo is never smaller than the start of the run.
    return (
        s[:line]
        + old
        + """        // repair_small reads in[split-1] as the exact cutoff. Preserve K
        // identical copies for that route even if the score proof is stronger.
        if (last > first && problem.seq_len-left_skip-(last-first) < 2*problem.topk)
          first = (bounds[0] + problem.topk + 3u) & ~3u;
"""
        + s[stop:]
    )


for n, p, t, label in [
    ("b26", "b02", "b19", "计数整行严格高分"),
    ("b27", "b02", "b20", "前 K 项下界证明"),
    ("b28", "b02", "b21", "下界并入左边界"),
    ("b29", "b13", "b22", "归约后合并下界"),
    ("b30", "b13", "b25", "归约后证明前 K 项下界"),
]:
    save(
        n,
        p,
        guarded(texts[t]),
        "guard small repair with K retained copies",
        label + "，保护短修复的 K 个副本",
    )
save(
    "b31",
    "b28",
    fast(texts["b28"]),
    "shortcut after guarded fold",
    "保护短修复后，热桶溢出直接发布桶内秩",
)


save(
    "b32",
    "b29",
    fast(texts["b29"]),
    "shortcut over reduced counts",
    "归约后热桶溢出直接发布桶内秩",
)
save(
    "b33",
    "b27",
    fast(texts["b27"]),
    "shortcut after prefix check",
    "前 K 项证明后热桶溢出直接发布桶内秩",
)


def earlier(s):
    i = s.index("struct TopKStreaming")
    head, body = s[:i], s[i:]
    body = body.replace(
        "      smem->count_gt = 0;",
        """      smem->count_gt = 0;
      smem->warp_sum[0] = left_skip;
      smem->warp_sum[1] = problem.seq_len;
      smem->warp_sum[2] = 0;""",
        1,
    )
    body = body.replace(
        """      if (tx == 0) { bounds[0] = left_skip; bounds[1] = problem.seq_len; bounds[2]=0; }
      __syncthreads();""",
        """      // On the direct path no prefix scan has overwritten the initial bounds.
      if (!direct) {
        if (tx == 0) { bounds[0] = left_skip; bounds[1] = problem.seq_len; bounds[2]=0; }
        __syncthreads();
      }""",
    )
    assert "On the direct path" in body
    return head + body


save(
    "b34",
    "b31",
    earlier(texts["b31"]),
    "initialize bounds with counters",
    "提早清理边界，热桶直接命中时省一处块同步",
)


def right(s):
    return s.replace(
        """        hi = min(hi, __shfl_xor(hi, m, 64));""",
        """      }
      const auto has_right=__ballot(hi < problem.seq_len);
      if (has_right) {
#pragma unroll
        for (int m = 32; m; m >>= 1) hi = min(hi, __shfl_xor(hi, m, 64));""",
        1,
    ).replace(
        "        atomicMin(bounds + 1, hi);",
        "        if (has_right) atomicMin(bounds + 1, hi);",
    )


save(
    "b35",
    "b31",
    right(texts["b31"]),
    "skip unchanged right wave",
    "波内无右边界时略过最小值归约",
)
save(
    "b36",
    "b32",
    earlier(texts["b32"]),
    "initialize bounds before reduced pass",
    "归约版在计数清零时初始化边界",
)


# b32 can also be reached by adding the same reduction to b31.
assert (
    texts["b31"].replace(
        "      if (hits) atomicAdd(&smem->histogram[hot], hits);\n      if (higher)",
        "      const auto total = warp::reduce_sum(hits);\n      if (tx % kWarpSize == 0 && total) atomicAdd(&smem->histogram[hot], total);\n      if (higher)",
    )
    == texts["b32"]
)
for p, n in [
    ("aw1", "ay3"),
    ("av3", "ay4"),
    ("b31", "b32"),
    ("b34", "b36"),
    ("ak2", "b32"),
    ("ak2", "b31"),
    ("ak2", "b36"),
]:
    (root / "patches" / f"{p}-{n}.diff").write_text(
        "".join(
            unified_diff(
                (src / (p + ".cu")).read_text().splitlines(True),
                (src / (n + ".cu")).read_text().splitlines(True),
                "a/" + p + ".cu",
                "b/" + p + ".cu",
            )
        )
    )


def complement(s, reduce=False):
    i = s.index("      uint32_t higher = 0;", s.index("struct TopKStreaming"))
    j = s.index("      if (higher) atomicAdd", i)
    body = s[i:j].replace("uint32_t higher = 0;", "uint32_t higher = 0, missed = 0;")
    body = body.replace(
        """          if (bin == hot) ++hits;
          else { higher += bin>hot; stash(bin,idx); }
        } else ++hits;""",
        """          if (bin != hot) { ++missed; higher += bin>hot; stash(bin,idx); }
        }""",
    )
    assert "++missed" in body
    end = body.index("\n", body.index("visit(problem.in[tail + tx]"))
    body = (
        body[:end]
        + """
      // Modulo-2^32 addition is order independent. Add the row length once
      // and subtract only non-hot items; the final counter is in [0,length].
      const uint32_t delta = (tx==0 ? problem.seq_len-left_skip : 0u) - missed;
"""
    )
    if reduce:
        body += """      const auto total = warp::reduce_sum(delta);
      if (tx % kWarpSize == 0 && total) atomicAdd(&smem->histogram[hot], total);
"""
    else:
        body += "      if (delta) atomicAdd(&smem->histogram[hot],delta);\n"
    return s[:i] + body + s[j:]


save(
    "b37",
    "b31",
    complement(texts["b31"]),
    "add row count once and subtract misses",
    "线程 0 一次加有效行长，再用无符号原子加扣除非热项",
)
save(
    "b38",
    "b32",
    complement(texts["b32"], True),
    "subtract misses after subgroup addition",
    "保持 32 线程归约，改为原子累加行长与非热项负计数",
)
save(
    "b39",
    "b37",
    earlier(texts["b37"]),
    "initialize bounds before subtracting misses",
    "补数法下提前初始化左右边界",
)


def one(s):
    i = s.index(
        "      const auto full = problem.seq_len / kVecSize;",
        s.index("      uint32_t higher = 0"),
    )
    j = s.index("\n", s.index("visit(problem.in[tail + tx]", i))
    return s[:i] + "      for_each_input(problem.in, problem.seq_len, visit);" + s[j:]


save(
    "b40",
    "b32",
    one(texts["b32"]),
    "reverse ablation of second prefetch",
    "b32 仅把双级预取退回原单级预取",
)
save(
    "b41",
    "b32",
    deep(texts["b32"], 3),
    "deeper pipeline after direct shortcut",
    "归约与直接秩路径上再深一级预取",
)
save(
    "b42",
    "b37",
    one(texts["b37"]),
    "one ahead after subtracting misses",
    "非热项补数法退回单级预取",
)


short_base = texts["b32"]


def pass_hot(s):
    pos = s.index("struct TopKRegister :")
    head, tail = s[:pos], s[pos:]
    tail = tail.replace(
        "uint32_t left_skip = 0) {", "uint32_t left_skip, uint32_t hot) {", 1
    )
    tail = tail.replace(
        """    const auto pivot = problem.in[left_skip + (problem.seq_len - left_skip) / 2];
    const auto hot = extract_coarse_bin<kHistBits, true>(pivot);
""",
        "",
    )
    tail, count = re.subn(
        r"(Register[24]::forward<[^>]+>\(problem,&smem,rem)\);", r"\1,common);", tail
    )
    assert count == 4
    return head + tail


save(
    "c01",
    "b32",
    pass_hot(short_base),
    "pass sampled coarse bin into register path",
    "复用分发处已读的中心粗桶",
)
centered = short_base.replace(
    """    const auto common = impl::extract_coarse_bin<12,true>(problem.in[center]);
    const auto probe = impl::extract_coarse_bin<12,true>(problem.in[rem + (threadIdx.x%64)]);""",
    """    const auto probe = impl::extract_coarse_bin<12,true>(problem.in[center-32+(threadIdx.x%64)]);
    const auto common = __shfl(probe,32,64);""",
)
save(
    "c02",
    "b32",
    centered,
    "center a wave of samples at the pivot",
    "用中心附近 64 项采样，广播第 32 号 lane 的桶",
)
save(
    "c03",
    "c02",
    pass_hot(centered),
    "reuse the broadcast bin",
    "把波内广播的中心桶复用于计数",
)


def pack(s):
    a = s.index("    const auto collect = ", s.index("struct TopKRegister :"))
    j = s.index("    if (take_all) return;", a)
    body = s[a:j].replace(
        "        if (idx < left_skip) return;",
        "        if (idx < left_skip) return 0u;",
    )
    body = body.replace("        problem.emit(0, idx);", "        return 1u;").replace(
        "    };\n#pragma unroll",
        """      return 0u;
    };
    // Every aligned vector lives entirely in one 8- or 16-bit output word.
    constexpr unsigned shift=kLocalVecs==2 ? 3 : 4;
    const auto merge=[&](uint32_t base, uint32_t bits) {
      if (bits) atomicOr(reinterpret_cast<uint32_t*>(problem.out)+(base>>shift),
                         bits << (base & ((1u<<shift)-1)));
    };
#pragma unroll""",
        1,
    )
    body = body.replace(
        """#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j)
        collect(local_vecs[i][j], base + j,saved[i][j]);""",
        """      uint32_t bits=0;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j)
        bits |= collect(local_vecs[i][j], base + j,saved[i][j])<<j;
      merge(base,bits);""",
    ).replace(
        "      collect(problem.in[idx],idx,extract_coarse_bin<kHistBits,true>(problem.in[idx]));",
        "      merge(idx,collect(problem.in[idx],idx,extract_coarse_bin<kHistBits,true>(problem.in[idx])));",
    )
    assert "merge(base,bits)" in body and "merge(idx" in body
    return s[:a] + body + s[j:]


special = short_base.replace(
    "        problem.emit(0, idx);",
    """        constexpr unsigned shift = kLocalVecs==2 ? 3 : 4;
        atomicOr(reinterpret_cast<uint32_t*>(problem.out)+(idx>>shift),
                 1u << (idx & ((1u<<shift)-1)));""",
    1,
)
save(
    "c05",
    "b32",
    special,
    "constant fold short mask width",
    "用寄存器模板参数固定每线程位宽",
)
save(
    "c04",
    "c05",
    pack(short_base),
    "one atomic OR for each four-item submask",
    "同向量的胜者先合并四位掩码再写一次 LDS",
)
a = short_base.index(
    "    const auto common =",
    short_base.index("    const auto center = rem + seq_len/2;"),
)
j = short_base.index("    if (problem.seq_len <= Register2", a)
save(
    "c06",
    "b32",
    short_base[:a]
    + """    constexpr bool aggregate=true;
"""
    + short_base[j:],
    "always aggregate the center bin",
    "省去投票，对中心桶始终按 32 线程归约",
)


save(
    "c07",
    "b32",
    texts["c04"].replace(
        "constexpr unsigned shift=kLocalVecs==2 ? 3 : 4;",
        "const unsigned shift=problem.seq_len<=8192 ? 3 : 4;",
    ),
    "merge four bits keeping the dynamic width",
    "保持原动态位宽，仅合并一个向量的四个胜者位",
)
save(
    "c08",
    "c04",
    pass_hot(texts["c04"]),
    "four-bit writes and pivot reuse",
    "在四位合并上复用已采样的中心桶",
)
save(
    "c09",
    "c08",
    pack(texts["c03"]),
    "four-bit writes and centered probes",
    "在合并与复用上改用中心波内采样",
)


def segments(file):
    data = (src / (file + ".cu")).read_text()
    a = data.index("struct TopKRegister :")
    b = data.index("struct TopKStreaming")
    c = data.index(
        "    const auto pos = rem +"
        if file in ("d06", "e01")
        else "    const auto center = rem + seq_len/2;"
    )
    d = data.index("    Streaming::forward<kPDL, kExactLowIdx>")
    return [data[:a], data[a:b], data[b:c], data[c:d], data[d:]]


ay3 = segments("ay3")
assert ay3[1::2] == segments("b32")[1::2]
# Preserve ay3's streaming, repair, launch ABI and independent test harness verbatim.
for n, p, other, title in [
    ("d01", "ay3", "c07", "动态位宽下每个向量合并四个胜者位"),
    ("d02", "d01", "c04", "四位合并固定掩码位宽"),
    ("d03", "d02", "c08", "合并后复用已取的中心桶"),
    ("d04", "d03", "c09", "改用中心波内采样广播"),
    ("d05", "ay3", "c05", "只固定宽度，不合并位图"),
]:
    body = ay3.copy()
    body[1::2] = segments(other)[1::2]
    result = "".join(body).splitlines(True)
    result[0] = result[0].replace("ay3.cu", n + ".cu")
    result[2] = f"// {n} | {p}: transplant the {other} short path into ay3\n"
    (src / (n + ".cu")).write_text("".join(result))
    assert segments(n)[2::2] == ay3[2::2]
    items[n] = dict(parent=p, change=title)
# Keep the pivot at floor(n/2) on lane 32. The longest row is 16384.
name = "d06"
variant = (src / "d04.cu").read_text().splitlines(True)
variant[0] = variant[0].replace("d04.cu", "d06.cu")
variant[2] = "// d06 | d04: sample 64 evenly distributed locations in short rows\n"
old = """    const auto center = rem + seq_len/2;
    const auto probe = impl::extract_coarse_bin<12,true>(problem.in[center-32+(threadIdx.x%64)]);"""
new = """    const auto pos = rem + ((threadIdx.x%64)*seq_len >> 6);
    const auto probe = impl::extract_coarse_bin<12,true>(problem.in[pos]);"""
s = "".join(variant)
assert s.count(old) == 1
(src / "d06.cu").write_text(s.replace(old, new))
items[name] = dict(
    parent="d04", change="64 个采样位置跨全行均匀分布，中心桶继续从 lane 32 广播"
)
assert segments(name)[2::2] == ay3[2::2]
assert segments("bj2")[1::2] == segments("ay3")[1::2]
assert segments("bn1")[1::2] == segments("d04")[1::2]
assert segments("bn1")[2::2] == segments("bj2")[2::2]
variant = (src / "bn1.cu").read_text().splitlines(True)
variant[0] = variant[0].replace("bn1.cu", "e01.cu")
variant[2] = "// e01 | bn1: sample 64 evenly distributed locations in short rows\n"
s = "".join(variant)
assert s.count(old) == 1
(src / "e01.cu").write_text(s.replace(old, new))
assert segments("e01")[1::2] == segments("d06")[1::2]
assert segments("e01")[2::2] == segments("bn1")[2::2]
items["e01"] = dict(
    parent="bn1", change="保持 bj2 修复和 bn1 写回，仅将短行采样均匀铺到全行"
)
for p, n in [(items[n]["parent"], n) for n in items if n.startswith("d")] + [
    ("ay3", "d06"),
    ("ay3", "bh0"),
    ("bh0", "bj2"),
    ("bj2", "bn1"),
    ("bn1", "e01"),
    ("ay3", "bn1"),
    ("bh0", "bn1"),
    ("bj2", "e01"),
    ("ay3", "e01"),
    ("bh0", "e01"),
    ("ay3", "bd2"),
    ("ay3", "bf1"),
    ("ay3", "bf2"),
    ("bd2", "bf1"),
    ("bd2", "bf2"),
    ("bf1", "bf2"),
    ("ay3", "bg1"),
    ("bf2", "bg1"),
    ("bd2", "bg1"),
    ("d05", "d02"),
    ("ay3", "d04"),
]:
    (root / "patches" / f"{p}-{n}.diff").write_text(
        "".join(
            unified_diff(
                (src / (p + ".cu")).read_text().splitlines(True),
                (src / (n + ".cu")).read_text().splitlines(True),
                "a/" + p + ".cu",
                "b/" + p + ".cu",
            )
        )
    )


(root / "edges.json").write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n")

# Break the imported bn4 repair change into independently compilable controls.
wave_base = (src / "bn4.cu").read_text()
start = wave_base.index(
    "      const auto lane=tx%64;",
    wave_base.index(
        "if (tx<64) {", wave_base.index("const uint32_t upper=threshold+limit;")
    ),
)
end = wave_base.index("      if (!tx) smem.digit=coverage", start)
scalar = """      uint32_t coverage=0;
#pragma unroll
      for (uint32_t j=0;j<4;++j) {
        const auto pivot=(j*2+1)*(length/8);
        const auto i=pivot+tx%64;
        coverage+=__popcll(__ballot(upper-radix_key(in[physical(i)])<2048));
      }
"""
mapped = (
    wave_base[start:end]
    .replace(
        "      AlignedVector<float,4> probes;\n      probes.load(in+physical(i));\n", ""
    )
    .replace("probes[j]", "in[physical(i)+j]")
)
for n, title, snippet in [
    ("f01", "share bn1 probes across waves", scalar),
    (
        "f02",
        "align the four scalar probe windows",
        scalar.replace("i=pivot+tx%64", "i=((pivot+pad)&~3u)-pad+tx%64"),
    ),
    ("f03", "assign four consecutive scalar probes per lane", mapped),
]:
    body = (wave_base[:start] + snippet + wave_base[end:]).splitlines(True)
    body[0] = body[0].replace("bn4.cu", n + ".cu")
    body[2] = f"// {n} | {title}\n"
    (src / (n + ".cu")).write_text("".join(body))
for p, n in [
    ("bn1", "bn4"),
    ("bn1", "f01"),
    ("f01", "f02"),
    ("f02", "f03"),
    ("f03", "bn4"),
    ("bn1", "f02"),
    ("bn1", "f03"),
]:
    (root / "patches" / f"{p}-{n}.diff").write_text(
        "".join(
            unified_diff(
                (src / (p + ".cu")).read_text().splitlines(True),
                (src / (n + ".cu")).read_text().splitlines(True),
                "a/" + p + ".cu",
                "b/" + n + ".cu",
            )
        )
    )
