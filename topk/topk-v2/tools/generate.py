"""Materialize standalone HIP files from the pinned SGLang prefill kernels."""

import os
import subprocess
from pathlib import Path

rev = "236bc3a6ced0abc3bb79f025cdd46e0946796759"
root = "python/sglang/kernels/jit/"


def read(file, old=False):
    return subprocess.check_output(
        [
            "git",
            "-C",
            os.environ["G"],
            "show",
            rev + ("^" if old else "") + ":" + root + file,
        ],
        text=True,
    )


impl = "include/sgl_kernel/deepseek_v4/topk_impl.cuh"
kernel = "csrc/deepseek_v4/topk_v2.cuh"
new, old = read(impl), read(impl, True)
v2, v1 = read(kernel), read(kernel, True)


def part(s, a, b):
    i = s.index(a)
    return s[i : s.index(b, i)]


def swap(s, a, b, t):
    return s.replace(part(s, a, b), t)


def make(flags):
    f = set(flags.split())
    # Start with the upstream parent. Select contiguous sections of the pinned patch.
    s = part(old, "namespace sglang {", "\n#ifndef USE_ROCM\n// ----------------")
    v = (
        part(v1, "namespace sglang {", "/// Metadata")
        + part(v1, "struct TopKRaggedParams", "\n#ifndef USE_ROCM")
        + part(v1, "template <typename F>", "template <bool kPDL, TopKMode")
        + part(v1, "/**\n * \\brief Ragged", "\n/**\n * \\brief Main")
    )
    if "early" in f:
        a = "// Radix base:"
        s = s[: s.index(a)] + part(new, a, "\n#ifndef USE_ROCM\n// ----------------")
        if "hot" not in f and "local" not in f:
            s = swap(
                s,
                "    // Sample only",
                "    __syncthreads();",
                part(
                    old,
                    "    // Phase 1: Load and build histogram",
                    "    __syncthreads();",
                ),
            )
        if "hint" in f:
            v = v.replace(
                "        const auto slot",
                "        out[1] = selected[1];\n        const auto slot",
            )
        else:
            s = (
                s.replace("((tx * kItems + i) << 12) | (topk - above)", "1u")
                .replace("          out[1] = smem->repair_hint;\n", "")
                .replace("          problem.out[1] = 0;\n", "")
            )
    if "marker" in f:
        v = v.replace(
            "        out[0] = -2;",
            "        if (params.capacity < gridDim.x) out[0] = -2;",
        )
    if "emit" in f or "bitmap" in f:
        a = "// The fast selector"
        s = s.replace(a, part(new, "template <uint32_t Words>", a) + a)
    if "emit" in f:
        s = swap(
            s,
            "// The fast selector",
            "// Exact selection",
            part(new, "// The fast selector", "struct RepairSmem"),
        )
        call = part(
            v2, "    static_assert(sizeof(smem) + sizeof(selected)", "  }\n#endif"
        )
        if "adapt" not in f:
            call = "    impl::emit_sorted<4>(selected, out, seq_len, offset, smem);\n"
        if "plane" not in f:
            s = s.replace("(word % Words) * threads + word / Words", "word").replace(
                "w * threads + tx", "tx * Words + w"
            )
        v = swap(v, "    impl::emit_sorted(", "  }\n#endif", call)
    if "radix" in f:
        body = part(new, "struct RepairSmem", "\n#endif")
        if "narrow" not in f:
            body = swap(body, "// The coarse key", "SGL_DEVICE void repair_exact", "")
            body = swap(
                body,
                "  const uint32_t hint",
                "  const uint32_t head",
                """  uint32_t threshold = 0;
  uint32_t limit = 0xffffffffu;
  uint32_t ties_left = k;
""",
            ).replace("narrow ? 9 : 27", "27")
        if "shard" not in f:
            body = body.replace("kShards = 8", "kShards = 1")
        if "xor" not in f:
            body = body.replace("digit ^ shard", "digit").replace("digit ^ s", "digit")
        if "vote" not in f:
            body = swap(
                body,
                "        const auto delta",
                "      }\n    }\n    __syncthreads();",
                "        add(v[j]);\n",
            )
        if "vec" not in f:
            body = swap(body, "  const uint32_t head", "  // A normal", "")
            body = swap(
                body,
                "    if (tx < head)",
                "    __syncthreads();",
                "    for (uint32_t i = tx; i < length; i += threads) add(in[i]);\n",
            )
        if "bitmap" not in f:
            body = body[: body.index("  // One bit")] + part(
                old, "  uint32_t base = 0;\n  for (uint32_t tile", "\n#endif"
            ).replace(", sums)", ", smem.sums)")
            body = swap(
                body,
                "  union {",
                "  uint32_t sums",
                "  uint32_t hist[kShards][kBins];\n",
            ).replace("  uint32_t num_greater;\n", "")
        else:
            if "unroll" not in f:
                body = body.replace("#pragma unroll 4", "#pragma unroll 1")
            if "transpose" not in f:
                body = body.replace("(word % 4) * threads + word / 4", "word").replace(
                    "w * threads + tx", "tx * 4 + w"
                )
            if "wide" not in f:
                body = (
                    body.replace("threads * 128", "threads * 32")
                    .replace("tx * 4 + w", "tx + w")
                    .replace("words[4]", "words[1]")
                    .replace("w < 4", "w < 1")
                    .replace("write_bitmap<4>", "write_bitmap<1>")
                    .replace("bits[4 *", "bits[1 *")
                )
            if "list" not in f:
                body = body.replace(
                    "  uint32_t greater[TopKConfig::kMaxTopK];\n", ""
                ).replace("  uint32_t num_greater;\n", "")
                body = body.replace(
                    "    if (tx == 0) smem.num_greater = 0;\n", ""
                ).replace(
                    "      if (key > threshold) smem.greater[atomicAdd(&smem.num_greater, 1u)] = i;\n",
                    "",
                )
                body = swap(
                    body,
                    "    for (uint32_t j = tx; j < smem.num_greater",
                    "    __syncthreads();",
                    """    for (uint32_t i = tx; i < size; i += threads) {
      if (extract_exact_bin<true>(in[start+i]) > threshold)
        atomicOr(smem.bits + word_index(i / 32), 1u << (i % 32));
    }
""",
                )
        s = swap(s, "// Exact selection", "\n#endif", body)
        v = v[: v.index("TOPK_KERNEL void topk_repair_kernel")] + part(
            v2, "TOPK_KERNEL void topk_repair_kernel", "\n/**"
        )
    if "local" in f and "hot" not in f:
        s = swap(
            s,
            "      const auto total = warp::reduce_sum(hits);",
            "    } else {",
            "      if (hits) atomicAdd(&smem->histogram[hot], hits);\n",
        )
    if "separate" in f:
        s = swap(
            s,
            "  union {\n    uint32_t hist[kShards]",
            "  uint32_t sums",
            """  uint32_t hist[kShards][kBins];
  uint32_t bits[TopKConfig::kBlockSize];
""",
        )
    if "noballot" in f:
        s = s.replace(
            "    const auto size = min(span, length - start);",
            "    const auto size = min(span, length - start);\n    smem.bits[tx]=0;\n    __syncthreads();",
        )
        s = swap(
            s,
            "      const uint64_t mask = __ballot(i < size",
            "      if (key > threshold) smem.greater"
            if "list" in f
            else "    }\n    __syncthreads();",
            """      if (i < size && key == threshold)
        atomicOr(smem.bits + word_index(i / 32), 1u << (i % 32));
""",
        )
    if "bits8" in f:
        s = (
            s.replace("kBins = 512", "kBins = 256")
            .replace("shift = 27", "shift = 24")
            .replace("shift -= 9", "shift -= 8")
        )
    if "noexit" in f:
        s = s.replace("    if (base == TopKConfig::kMaxTopK) break;", "")
    if "serial" in f:
        s = s.replace(
            "uint32_t prefix_sum = warp::reduce_sum(lane_id < warp_id ? tmp : 0);",
            "uint32_t prefix_sum = 0;\n    for (uint32_t j=0;j<warp_id;j++) prefix_sum += smem->warp_sum[j];",
        )
    if "coarse11" in f:
        s = s.replace("TopKRadixBase<12>", "TopKRadixBase<11>")
    if "reg2" in f or "reg4" in f:
        target = "Register2" if "reg2" in f else "Register4"
        v = v.replace(target + "::forward<", "Streaming::forward<")
    if "allscan" in f:
        v = v.replace(
            "if (problem.seq_len <= Register2",
            """if constexpr (kExactLowIdx) {
    if (threadIdx.x == 0) selected[0] = -2;
  } else if (problem.seq_len <= Register2""",
        )
    for i in (1, 2):
        if f"scalar{i}" in f or f"late{i}" in f:
            fn = part(
                s,
                "  template <typename F>\n  SGL_DEVICE static void for_each_input",
                "  SGL_DEVICE static void find_threshold",
            )
            extra = fn.replace("void for_each_input", "void alternate")
            if f"scalar{i}" in f:
                extra = (
                    extra[: extra.index("    const uint32_t num_full")]
                    + "    for (uint32_t j=tx;j<seq_len;j+=kBlockSize) fn(in[j],j);\n  }\n\n"
                )
            else:
                extra = swap(
                    extra,
                    "    vec_t next_vec;",
                    "#pragma unroll",
                    """    for (uint32_t vi=tx; vi<num_full; vi+=kBlockSize) {
      vec_t cur;
      cur.load(in, vi);
      const auto base = vi * kVecSize;
""",
                )
            s = s.replace(fn, fn + extra)
            begin = s.index("struct TopKStreaming")
            if i == 2:
                begin = s.index("    // Phase 3: Collect candidates", begin)
            s = s[:begin] + s[begin:].replace(
                "for_each_input(problem", "alternate(problem", 1
            )
    if "scalar4" in f:
        # Keep ownership and alignment prologue; force four scalar memory operations.
        s = swap(
            s,
            "      AlignedVector<float, 4> v;",
            "#pragma unroll",
            "      const volatile float* v = in + i;\n",
        )
    if "norepairbreak" in f:
        s = s.replace("start < length && base < k", "start < length")
    if "independent" in f:
        s = swap(
            s,
            "  union {\n    uint32_t hist[kShards]",
            "  uint32_t sums",
            "  uint32_t hist[kShards][kBins];\n  uint32_t bits["
            + ("4" if "wide" in f else "1")
            + " * TopKConfig::kBlockSize];\n"
            + ("  uint32_t greater[TopKConfig::kMaxTopK];\n" if "list" in f else ""),
        )
    if "noballot" in f and "wide" in f:
        s = s.replace(
            "smem.bits[tx]=0;",
            "for (uint32_t w=tx;w<4*threads;w+=threads) smem.bits[w]=0;",
        )
    if "rank" in f:
        s = swap(
            s,
            "  const auto prefix = warp_inclusive_sum(lane, sums[lane]);",
            "\n}",
            """  uint32_t prior=0, total=0;
  for (uint32_t j=0; j<kWarpSize; ++j) {
    const auto x = sums[j];
    total += x;
    if (j < warp) prior += x;
  }
  __syncthreads();
  return {inc-count+prior,total};""",
        )
    if "list" in f:
        assert "smem.greater[atomicAdd(&smem.num_greater, 1u)] = i;" in s
    if "histread" in f:
        s = s.replace(
            "    const auto hist_vec = smem->hist_vecs[tx];",
            "    const uint32_t* hist_vec = smem->histogram + tx * kItems;",
        )
    if "histwrite" in f:
        i = s.index("struct TopKStreaming")
        s = s[:i] + swap(
            s[i:],
            "      Smem::kHistVec hist_vec;",
            "    }\n    if (tx == 0)",
            """#pragma unroll
      for (uint32_t j=0; j<4; ++j) smem->histogram[4*tx+j]=0;
""",
        )
    if "volatile" in f:
        s = s.replace(
            "const uint32_t* hist_vec =", "const volatile uint32_t* hist_vec ="
        ).replace(
            "smem->histogram[4*tx+j]=0;",
            "static_cast<volatile uint32_t*>(smem->histogram)[4*tx+j]=0;",
        )
    if "full" in f:
        assert (
            part(new, "namespace sglang {", "\n#ifndef USE_ROCM\n// ----------------")
            == s
        )
    capacity = "rows" if "queue" in f else "std::min(rows,cu)"
    grid = (
        "std::min(rows,4*kOccupancy*cu)"
        if "cap" in f
        else "rows"
        if "grid" in f
        else "std::min(rows,cu)"
    )
    run = (
        Path("tools/run.inc")
        .read_text()
        .replace("CAPACITY_EXPR", capacity)
        .replace("GRID_EXPR", grid)
    )
    if "allscan" in f:
        run = run.replace("if (phase==4) return 0;", "if (phase==4) return 1;")
    return Path("tools/hip.inc").read_text() + s + "\n}}\n" + v + "\n}\n" + run


steps = "grid queue marker early hint radix vec vote shard xor narrow bitmap list wide transpose unroll local hot emit plane adapt cap".split()


def save(directory, name, flags):
    path = Path(directory, name + ".cu")
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        f"""// hipcc -O3 -std=c++20 --offload-arch=gfx938 {path.name} -o test && ./test C
// DTK 26.04.1. SGLang {rev} vs 9a0f4fa266. Apache-2.0.
// {name} | {flags or "parent"} (see coverage.md)
// Upstream credits: vLLM persistent_topk.cuh and FlashInfer topk.cuh.
"""
        + make(flags)
    )


if __name__ == "__main__":
    for n in range(len(steps) + 1):
        save(
            "restore",
            f"r{n:02}",
            " ".join(steps[:n]) + (" full" if n == len(steps) else ""),
        )
    for tag, n in dict(
        scalar1=0,
        scalar2=0,
        late1=0,
        late2=0,
        serial=0,
        coarse11=0,
        noexit=0,
        allscan=0,
        reg2=0,
        reg4=0,
        bits8=6,
        separate=12,
        noballot=12,
    ).items():
        save("controls", "x_" + tag, " ".join(steps[:n] + [tag]))
    for n, flags in enumerate(
        [
            "",
            "early",
            "early radix",
            "early radix vec",
            "early radix vec vote",
            "early radix vec vote hint narrow",
            "early radix vec vote hint narrow bitmap",
            "early radix vec vote hint narrow bitmap list",
        ]
    ):
        save("mainline", f"p{n:02}", flags)
    clean = "early radix vec vote hint narrow bitmap list"
    for tag, suffix in dict(
        grid="grid",
        queue="grid queue",
        cap="cap",
        wide="wide",
        shard="shard",
        unroll="unroll",
        hot="local hot",
        norepairbreak="norepairbreak",
    ).items():
        save("controls", "y_" + tag, clean + " " + suffix)
    save("controls", "y_hint", "early radix vec vote hint")
    save("controls", "y_scalar4", "early radix vec scalar4")
    save("controls", "x_scalar4", " ".join(steps[:7]) + " scalar4")
    q = clean.removesuffix(" list") + " independent noballot"
    for tag, suffix in dict(
        q06="",
        q07=" list",
        q08=" list wide",
        q09=" list wide grid",
        q10=" list wide grid queue",
        q11=" list wide grid queue marker",
        q12=" list wide grid queue marker cap",
        z_grid=" list grid",
        z_cap=" list grid cap",
        z_exit=" list norepairbreak",
        z_trans=" list wide grid transpose",
        z_unroll=" list wide grid unroll",
    ).items():
        save("trial", tag, q + suffix)
    save("trial", "z_rank", "rank")
    save("trial", "z_vote", q.replace(" noballot", ""))
    save("trial", "z_union", q.replace(" independent", ""))
    save("trial", "z_ballot", q.replace(" noballot", "") + " list wide grid")
    save("trial", "z_merge", clean + " wide grid")
    for tag in ("histread", "histwrite"):
        save("controls", "h_" + tag, tag)
        save("controls", "h_" + tag + "_forced", tag + " volatile")
