"""Generate standalone, ABI-compatible HIP tests from q09."""

from pathlib import Path

src = Path("src")
src.mkdir(exist_ok=True)
base = Path("../topk-v2/trial/q09.cu").read_text()


# Add a diffuse control. The affine permutation takes each integer once before truncation.
def harness(s):
    return (
        s.replace(
            '} else if(strchr("FSMRTP",mode)||r>=850) {',
            """} else if(mode=='U') {
      for(int i=0;i<n;i++) x[i]=float(int((uint32_t(i)*77471u+uint32_t(r)*997u)&131071u)-65536);
      std::vector<int> v(n);
      std::iota(v.begin(),v.end(),0);
      std::partial_sort(v.begin(),v.begin()+k,v.end(),[&](int a,int b){ return x[a]>x[b]; });
      std::sort(v.begin(),v.begin()+k);
      std::copy_n(v.begin(),k,dst);
    } else if(strchr("FSMRTP",mode)||r>=850) {""",
        )
        .replace('int count=strchr("FSMRTP",mode)', 'int count=strchr("FSMRTPU",mode)')
        .replace("if(mode=='C'){\n    hipEvent_t mid;", "{\n    hipEvent_t mid;")
    )


base = harness(base)
a = base.index("    for_each_input", base.index("// Phase 1: Load and build histogram"))
b = base.index("    __syncthreads();", a)
orig = base[a:b]


def save(name, text, desc):
    text = (
        text.replace("q09.cu", name + ".cu")
        .replace("// q09 |", "// " + name + " | " + desc + " | q09 +")
        .replace("(see coverage.md)", "(see ../README.md)")
    )
    (src / (name + ".cu")).write_text(text)


save("q09", base, "control")
save("r22", harness(Path("../topk-v2/restore/r22.cu").read_text()), "reference")


def local(index, reduction=False):
    sample = f"""    const auto hot = extract_coarse_bin<kHistBits, true>(problem.in[{index}]);
    uint32_t hits = 0;
"""
    loop = orig.replace(
        "atomicAdd(&smem->histogram[bin], 1);",
        "if (bin == hot) ++hits;\n      else atomicAdd(&smem->histogram[bin], 1);",
    )
    flush = """    if (hits) atomicAdd(&smem->histogram[hot], hits);
"""
    if reduction:
        flush = """    const auto total = warp::reduce_sum(hits);
    if (tx % kWarpSize == 0) atomicAdd(&smem->histogram[hot], total);
"""
    return sample + loop + flush


mid = "left_skip + (problem.seq_len - left_skip) / 2"


def variant(n, code, desc):
    save(n, base[:a] + code + base[b:], desc)


variant("s01", local("left_skip"), "thread count first bin")
variant("s02", local(mid), "thread count middle bin")
variant("s03", local("tx * 4 + left_skip"), "per-thread sample")
variant("s04", local(mid, True), "middle bin with warp sum")
variant("s05", local("left_skip + 1"), "second sample")


def pad(loop):
    return "".join(
        "  " + line if line.strip() else line for line in loop.splitlines(keepends=True)
    )


def gate(test, hot="m", extra="", body=None):
    sample = f"""    const auto m = extract_coarse_bin<kHistBits, true>(problem.in[{mid}]);
    const auto n = extract_coarse_bin<kHistBits, true>(problem.in[{mid} + 1]);
"""
    body = body or local(mid)
    body = "    const auto hot = " + hot + ";\n" + body.split("\n", 1)[1]
    return (
        sample
        + extra
        + "    if ("
        + test
        + ") {\n"
        + pad(body)
        + "    } else {\n"
        + pad(orig)
        + "    }\n"
    )


third = f"""    const auto t = extract_coarse_bin<kHistBits, true>(problem.in[{mid} + 2]);
"""
pair = gate("m == n")
vote = gate("m == n || m == t || n == t", "m == n ? m : t", third)
variant("s06", pair, "two adjacent middle samples gate local counts")
variant("s07", vote, "three adjacent middle samples vote")
variant(
    "s08",
    pair.replace(mid + " + 1", "left_skip + (problem.seq_len - left_skip) / 4"),
    "two distant interior samples gate local counts",
)


def raw(body):
    line = "      const auto bin = extract_coarse_bin<kHistBits, kExactLowIdx>(val);"
    body = body.replace(
        line,
        f"""      if (__float_as_uint(val) == __float_as_uint(problem.in[{mid}])) {{ ++hits; return; }}
"""
        + line,
        1,
    )
    return body


variant("s09", raw(local(mid)), "raw sample match bypasses coarse conversion")
variant("s10", raw(pair), "two samples with raw sample match")


def stream(p):
    return base[:a] + p + base[b:]


# Fast reject in the second pass only when the exact boundary is normal and finite.
def compare(p, only_low=False):
    c = p.index(
        "    for_each_input",
        p.index("// Phase 3: Collect candidates", p.index("struct TopKStreaming")),
    )
    d = p.index("\n    // Phase 4", c)
    collect = p[c:d]
    line = "      const auto bin = kExactLowIdx ? extract_coarse_bin<kHistBits, true>(val) : 0;"
    pred = """    // Normal finite thresholds have representable FP32 midpoints.
    // Negative midpoint ties round down in ordered-key space.
    const bool normal = (threshold_bin > 0x040 && threshold_bin < 0x7c0) ||
                        (threshold_bin > 0x840 && threshold_bin < 0xfbf);
"""
    if only_low:
        return (
            p[:c]
            + pred
            + collect.replace(line, "      if (normal && val < v_lo) return;\n" + line)
            + p[d:]
        )
    fast = (
        collect.replace(line + "\n", "")
        .replace("kExactLowIdx ? bin > threshold_bin : val >= v_hi", "val >= hi")
        .replace("kExactLowIdx ? bin == threshold_bin : val >= v_lo", "val >= lo")
    )
    return (
        p[:c]
        + pred
        + """    if (normal) {
      const uint32_t open = threshold_bin < 0x800;
      const auto lo = __uint_as_float(__float_as_uint(v_lo) - open);
      const auto hi = __uint_as_float(__float_as_uint(v_hi) - open);
"""
        + pad(fast)
        + "    } else {\n"
        + pad(collect)
        + "    }\n"
        + p[d:]
    )


def compact(p):
    # Normalize input signed zero, never a rounded negative subnormal.
    def move(piece):
        return piece.replace(
            "extract_coarse_bin<kHistBits, kExactLowIdx>(val)", "stream_key(val)"
        )

    end = p.index("// Phase 2: Find the threshold bin", a)
    return (
        p[:a]
        + """    const auto stream_key = [](float v) -> uint32_t {
      uint32_t bits = __float_as_uint(v);
      uint32_t h = __half_as_ushort(__float2half_rn(v));
      uint32_t key = (h & 0x8000u) ? (h ^ 0xffffu) : (h ^ 0x8000u);
      if (bits == 0x80000000u) key = 0x8000u;
      return (bits & 0x7fffffffu) > 0x7f800000u ? 0u : (key >> 4);
    };
"""
        + move(p[a:end])
        + p[end:]
    )


def vector(p):
    start = p.index("      for_each_input", a)
    end = p.index("      if (hits)", start)
    body = p[start:end]
    cb = body[body.index("[&]") : body.index("});") + 1]
    return (
        p[:start]
        + f"""      const auto visit = {cb};
      const auto sample = __float_as_uint(problem.in[{mid}]);
      const uint32_t nv = problem.seq_len / kVecSize;
      uint32_t vi = tx;
      vec_t next;
      if (vi < nv) next.load(problem.in, vi);
      while (vi < nv) {{
        const auto cur = next;
        const auto i = vi * kVecSize;
        vi += kBlockSize;
        if (vi < nv) next.load(problem.in, vi);
        bool same = i >= left_skip;
#pragma unroll
        for (int j = 0; j < kVecSize; ++j) same &= __float_as_uint(cur[j]) == sample;
        if (same) hits += kVecSize;
        else {{
#pragma unroll
          for (int j = 0; j < kVecSize; ++j) visit(cur[j], i+j);
        }}
      }}
      const auto tail = nv * kVecSize + tx;
      if (tail < problem.seq_len) visit(problem.in[tail], tail);
"""
        + p[end:]
    )


s10 = stream(raw(pair))
save("s11", compare(s10), "exact normal boundary on second pass")
save("s12", compare(s10, True), "cheap rejection on second pass")
save(
    "s13",
    compact(s10),
    "stream coarse key using post-conversion sign and NaN correction",
)
save("s14", vector(s10), "test a whole vector for identical bits")
save("s15", compare(base), "boundary on q09 second pass")

s11 = compare(s10)
s16 = compare(stream(raw(local(mid))))
save("s16", s16, "second pass boundary without entropy gate")


def reg(p, method):
    c = p.index("    const auto count_bin =")
    d = p.index("    vec_t local_vecs", c)
    e = p.index("    __syncthreads();", d)
    line = "      atomicAdd(&smem->histogram[extract_coarse_bin<kHistBits, kExactLowIdx>(val)], 1);"
    body = p[c:d]
    before = f"""    const auto pivot = problem.in[{mid}];
    const auto hot = extract_coarse_bin<kHistBits, true>(pivot);
    uint32_t hits = 0;
"""
    op = """      const auto bin = extract_coarse_bin<kHistBits, true>(val);
      if (bin == hot) ++hits;
      else atomicAdd(&smem->histogram[bin], 1);"""
    post = """    if (hits) atomicAdd(&smem->histogram[hot], hits);
"""
    if method == "raw":
        op = (
            "      if (__float_as_uint(val) == __float_as_uint(pivot)) { ++hits; return; }\n"
            + op
        )
    if method == "wave":
        post = """    const auto total = warp::reduce_sum(hits);
    if (tx % kWarpSize == 0) atomicAdd(&smem->histogram[hot], total);
"""
    if method == "dual":
        before += """    const auto other = extract_coarse_bin<kHistBits, true>(problem.in[left_skip]);
    uint32_t extra = 0;
"""
        op = op.replace(
            "      else atomicAdd",
            "      else if (bin == other) ++extra;\n      else atomicAdd",
        )
        post += "    if (extra) atomicAdd(&smem->histogram[other], extra);\n"
    return p[:c] + before + body.replace(line, op) + p[d:e] + post + p[e:]


save("s17", reg(s11, "single"), "register paths count middle bin")
save("s18", reg(s11, "dual"), "register paths count middle and first bins")
save("s19", reg(s11, "wave"), "register paths wave reduce middle hits")
save("s20", reg(s11, "raw"), "register paths raw shortcut")


def stash(p):
    # trial_count lives in the padding between the two aligned counters.
    p = p.replace(
        "alignas(128) uint32_t count_eq;",
        "alignas(128) uint32_t count_eq;\n    uint32_t trial_count;",
    )
    off = p.index("struct TopKStreaming")
    pre, p = p[:off], p[off:]
    p = p.replace(
        "smem->count_gt = 0;", "smem->count_gt = 0;\n      smem->trial_count = 0;", 1
    )
    op = "else atomicAdd(&smem->histogram[bin], 1);"
    assert op in p
    p = p.replace(
        op,
        """else {
          atomicAdd(&smem->histogram[bin], 1);
          if (bin > hot) {
            const auto pos = atomicAdd(&smem->trial_count, 1u);
            if (pos < problem.topk) problem.emit(pos, idx);
          }
        }""",
        1,
    )
    return pre + p.replace(
        "    // Phase 2: Find the threshold bin",
        """    // Exactly K scores strictly above the sampled bucket imply a complete set.
    // Otherwise the normal selector overwrites the entire scratch result or its marker.
    if (smem->trial_count == problem.topk) return;

    // Phase 2: Find the threshold bin""",
        1,
    )


def first_stash(p):
    off = p.index("struct TopKStreaming")
    pre, p = p[:off], p[off:]
    p = p.replace(
        "    if (m == n) {",
        """    const auto candidate = extract_coarse_bin<kHistBits, true>(problem.in[left_skip]);
    if (m == n) {""",
        1,
    )
    p = p.replace(
        "else atomicAdd(&smem->histogram[bin], 1);",
        """else {
          const auto pos = atomicAdd(&smem->histogram[bin], 1);
          if (bin == candidate && pos < problem.topk) problem.emit(pos, idx);
        }""",
        1,
    )
    p = p.replace(
        "    // Phase 3: Collect candidates.",
        """    // This histogram entry is read only before reusing the union.
    const bool complete = m == n && candidate != m && candidate == smem->threshold_bin &&
                          smem->histogram[candidate] == problem.topk;
    __syncthreads();
    if (complete) return;
    // Phase 3: Collect candidates.""",
        1,
    )
    # Equal bucket size alone is not enough if a strictly higher score exists!
    pre = pre.replace(
        "alignas(128) uint32_t count_eq;",
        "alignas(128) uint32_t count_eq;\n    uint32_t count_above;",
    ).replace(
        "smem->threshold_bin = tx * kItems + i;",
        "smem->threshold_bin = tx * kItems + i;\n        smem->count_above = above;",
    )
    p = p.replace(
        "candidate == smem->threshold_bin &&",
        "candidate == smem->threshold_bin && smem->count_above == 0 &&",
    )
    return pre + p


s21 = stash(s11)
save("s21", s21, "stash above-pivot indices and skip collect if exactly K")
save("s22", stash(s16), "ungated above-pivot stash")
save(
    "s23",
    first_stash(s11),
    "reuse first bucket atomic return if it holds all K winners",
)


def certify(p):
    p = p.replace(
        "    if (smem->trial_count == problem.topk) return;",
        """    if (smem->trial_count == problem.topk) return;
    if (m == n && smem->trial_count < problem.topk && smem->histogram[m] > kMaxNumTie) {
      // The sampled bucket covers rank K and must overflow. Publish the ordinary hint.
      if (tx == 0) {
        problem.out[0] = -2;
        problem.out[1] = (m << 12) | (problem.topk - smem->trial_count);
      }
      return;
    }""",
    )
    return p


save("s24", certify(s21), "use proven hot-bucket overflow to bypass the prefix scan")


def consensus(s):
    off = s.index("struct TopKStreaming")
    pre, s = s[:off], s[off:]
    a = s.index("    const auto m =")
    b = s.index("      uint32_t hits", a)
    return (
        pre
        + s[:a]
        + """    // Distribute probes over the valid interval, including misaligned rows.
    const auto quarter = (problem.seq_len - left_skip) / 4;
    const auto x = problem.in[left_skip + quarter];
    const auto y = problem.in[left_skip + 2 * quarter];
    const auto z = problem.in[left_skip + 3 * quarter];
    const auto bx = extract_coarse_bin<kHistBits, true>(x);
    const auto by = extract_coarse_bin<kHistBits, true>(y);
    const auto bz = extract_coarse_bin<kHistBits, true>(z);
    if (bx == by || bx == bz || by == bz) {
      const auto hot = bx == by ? bx : bz;
      const auto sample = bx == by ? x : z;
"""
        + s[b:].replace(
            f"__float_as_uint(problem.in[{mid}])", "__float_as_uint(sample)"
        )
    )


s25 = consensus(s11)
s26 = consensus(s21)
save("s25", s25, "majority of three distributed probes")
save("s26", s26, "majority of three distributed probes with stash")


def limited(s):
    # Never truncate histogram counts. Suppress all further speculative
    # reservations after this lane's local quota is exceeded.
    s = s.replace(
        "      uint32_t hits = 0;", "      uint32_t hits = 0, seen_above = 0;"
    )
    s = s.replace("if (bin > hot) {", "if (bin > hot && ++seen_above <= 4) {")
    s = s.replace(
        "      if (hits) atomicAdd",
        """      // Saturation forces the complete histogram path.
      if (seen_above > 4) atomicOr(&smem->trial_count, 0x80000000u);
      if (hits) atomicAdd""",
    )
    return s


save("s27", limited(s21), "cap speculative reservations at four per thread")
save("s28", limited(s26), "cap speculative reservations with distributed probes")
# Separate stress driver, compatible with each standalone version.
probe = base.replace(
    "} else if(mode=='U') {",
    """} else if(strchr("DJAW",mode)) {
      if (mode=='W') {
        // Exactly K winners, two of which coincide with the adjacent probes.
        std::fill_n(x,2046,1.f);
        x[n/2]=x[n/2+1]=1.f;
      } else if (mode=='A') {
        // A diffuse row with two exceptionally low, identical middle elements.
        for(int i=0;i<n;i++) x[i]=float(int((uint32_t(i)*77471u+uint32_t(r)*997u)&131071u)-65536);
        x[n/2]=x[n/2+1]=-INFINITY;
      } else {
        for(int i=0;i<n;i++) {
          const unsigned u=uint32_t(i)*2654435761u+uint32_t(r)*37u;
          if(mode=='D'||i%16==0) x[i]=-1.f+float(u%3073)*0x1p-24f;
        }
        x[n-1]=INFINITY;
      }
      std::vector<int> v(n);
      std::iota(v.begin(),v.end(),0);
      std::partial_sort(v.begin(),v.begin()+k,v.end(),[&](int a,int b) {
        return x[a]>x[b] || (x[a]==x[b] && a<b);
      });
      std::sort(v.begin(),v.begin()+k);
      std::copy_n(v.begin(),k,dst);
    } else if(mode=='U') {""",
).replace(
    'strchr("FSMRTPU",mode)?0:std::min(rows,850);',
    'strchr("FSMRTPUAW",mode)?0:(strchr("DJ",mode)?rows:std::min(rows,850));',
)
Path("tools/probe.cu").write_text(
    probe.replace("q09.cu", "probe.cu").replace(
        "// q09 |", "// Additional test driver for D/J/A/W |"
    )
)


def reuse(p):
    off = p.index("struct TopKStreaming")
    pre, s = p[:off], p[off:]
    s = s.replace(
        "    const auto hot = extract_coarse_bin",
        """    const auto candidate = extract_coarse_bin<kHistBits, true>(problem.in[left_skip]);
    const auto hot = extract_coarse_bin""",
        1,
    )
    assert "else atomicAdd(&smem->histogram[bin], 1);" in s
    s = s.replace(
        "else atomicAdd(&smem->histogram[bin], 1);",
        """else {
        const auto pos = atomicAdd(&smem->histogram[bin], 1);
        if (bin == candidate && pos < problem.topk) problem.emit(pos, idx);
      }""",
        1,
    )
    pre = pre.replace(
        "alignas(128) uint32_t count_eq;",
        "alignas(128) uint32_t count_eq;\n    uint32_t count_above;",
    ).replace(
        "smem->threshold_bin = tx * kItems + i;",
        "smem->threshold_bin = tx * kItems + i;\n        smem->count_above = above;",
    )
    return pre + s.replace(
        "    // Phase 3: Collect candidates.",
        """    const bool complete = candidate != hot && candidate == smem->threshold_bin &&
                          smem->count_above == 0 && smem->histogram[candidate] == problem.topk;
    __syncthreads();
    if (complete) return;
    // Phase 3: Collect candidates.""",
        1,
    )


s29 = reuse(s16)
save("s29", s29, "reuse first bucket atomic return without entropy gate")
save(
    "s30",
    reuse(stream(raw(local(mid)))),
    "atomic return without second-pass FP32 boundaries",
)
save("s31", reuse(stream(local(mid))), "atomic return on original middle-bin scheme")

save("s32", reg(s29, "wave"), "register subgroup counts on first-bucket reuse")
s33 = consensus(first_stash(s11))
# Keep the chosen bucket and gate visible after histogram reuse.
s33 = s33.replace(
    "    if (bx == by || bx == bz || by == bz) {\n      const auto hot = bx == by ? bx : bz;",
    """    const auto candidate = extract_coarse_bin<kHistBits, true>(problem.in[left_skip]);
    const auto hot = bx == by ? bx : bz;
    const bool common = bx == by || bx == bz || by == bz;
    if (common) {""",
).replace(
    "const bool complete = m == n && candidate != m",
    "const bool complete = common && candidate != hot",
)
save("s33", s33, "distributed probe voting with first-bucket reuse")
save("s34", reg(s33, "wave"), "distributed probes and short-row subgroup reduction")

# Exercise simultaneous outliers at all the distributed sample positions.
stress = (
    probe.replace('strchr("DJAW",mode)', 'strchr("DJAWQV",mode)')
    .replace(
        "if (mode=='W') {",
        """if (mode=='Q') {
        std::fill_n(x,2045,1.f);
        for(int i=1;i<=3;i++) x[i*(n/4)]=1.f;
      } else if (mode=='V') {
        for(int i=0;i<n;i++) x[i]=float(int((uint32_t(i)*77471u+uint32_t(r)*997u)&131071u)-65536);
        for(int i=1;i<=3;i++) x[i*(n/4)]=-INFINITY;
      } else if (mode=='W') {""",
    )
    .replace('strchr("FSMRTPUAW",mode)', 'strchr("FSMRTPUAWQV",mode)')
)
Path("tools/stress.cu").write_text(
    stress.replace("q09.cu", "stress.cu").replace(
        "// q09 |", "// Stress driver for D/J/A/W/Q/V |"
    )
)


def waveprobe(s):
    start = s.index("    // Distribute probes")
    finish = s.index("      uint32_t hits", start)
    first_bucket = "const auto candidate" in s[start:finish]
    sample = """    // Both halves of every wave inspect the same 32 valid elements.
    const auto probe_start = left_skip + (problem.seq_len - left_skip) / 2;
    const auto probe = problem.in[probe_start + tx % kWarpSize];
    const auto key = extract_coarse_bin<kHistBits, true>(probe);
    const auto first_key = __shfl(key, 0, 32);
    const auto mask = static_cast<uint32_t>(__ballot(key == first_key));
    // The first distinct key is a second candidate, not a proof of dominance.
    const int lane = __popc(mask) >= 16 ? 0 : __ffs(~mask) - 1;
    const auto sample = __shfl(probe, lane, 32);
    const auto hot = __shfl(key, lane, 32);
    const bool common = __popc(static_cast<uint32_t>(__ballot(key == hot))) >= 16;
"""
    if first_bucket:
        sample += "    const auto candidate = extract_coarse_bin<kHistBits, true>(problem.in[left_skip]);\n"
    return s[:start] + sample + "    if (common) {\n" + s[finish:]


s35 = waveprobe(s33)
save("s35", s35, "two candidate subwarp sampler with quorum")
save("s36", reg(s35, "wave"), "subwarp sampler with short-row reduction")
save("s37", waveprobe(s26), "above-bucket stash with subwarp sampler")
save("s38", limited(waveprobe(s26)), "bounded above-bucket stash with subwarp sampler")

# Diffuse register-length cases and a fully contaminated 32-item window.
short = (
    stress.replace(
        "mode=='R'?8188:mode=='T'?16380",
        'strchr("RI",mode)?8188:strchr("TO",mode)?16380',
    )
    .replace('strchr("DJAWQV",mode)', 'strchr("DJAWQVKX",mode)')
    .replace(
        "if (mode=='Q') {",
        """if (mode=='K') {
        for(int i=0;i<n;i++) x[i]=float(int((uint32_t(i)*77471u+uint32_t(r)*997u)&131071u)-65536);
        std::fill_n(x+n/2,32,-INFINITY);
      } else if (mode=='X') {
        std::fill_n(x,2016,1.f);
        std::fill_n(x+n/2,32,1.f);
      } else if (mode=='Q') {""",
    )
    .replace("else if(mode=='U')", 'else if(strchr("UIO",mode))')
    .replace("FSMRTPUAWQV", "FSMRTPUAWQVIOKX")
)
Path("tools/short.cu").write_text(
    short.replace("q09.cu", "short.cu").replace(
        "// q09 |", "// Additional controls I/O/K/X |"
    )
)


def distributed(s, groups):
    # Partition valid positions into equal-width strata. For each stratum
    # read its center and adjacent elements from consecutive lanes.
    assert 32 % groups == 0
    a = s.index("    // Both halves of every wave")
    b = s.index("    const auto key = extract_coarse_bin", a)
    return (
        s[:a]
        + f"""    // Each half-wave reads {groups} groups of {32 // groups} values.
    // The streaming route is longer than 16K, so the last group fits.
    constexpr uint32_t groups = {groups}, width = 32 / groups;
    const uint32_t lane_id = tx % kWarpSize;
    const auto step = (problem.seq_len - left_skip) / (2 * groups);
    const auto pos = left_skip + (2 * (lane_id / width) + 1) * step + lane_id % width;
    const auto probe = problem.in[pos];
"""
        + s[b:]
    )


s36 = reg(s35, "wave")
save("s39", distributed(s36, 32), "sample one value from each of 32 strata")
save("s40", distributed(s36, 4), "sample four contiguous groups of eight")
save("s41", distributed(s36, 8), "sample eight contiguous groups of four")


# Dense short rows can be slower when every lane compares to a rare pivot.
def reg_gate(s):
    a = s.index("    uint32_t hits = 0;", s.index("struct TopKRegister"))
    b = s.index("    vec_t local_vecs", a)
    c = s.index("#pragma unroll", s.index("      local_vecs[i].load", b))
    d = s.index("    __syncthreads();", c)
    count = s[a:b].replace("if (bin == hot)", "if (enabled && bin == hot)")
    loop = (
        s[c:d]
        .replace(
            "    const auto total = warp::reduce_sum(hits);",
            "    if constexpr (enabled) {\n      const auto total = warp::reduce_sum(hits);",
        )
        .replace(
            "    if (tx % kWarpSize == 0) atomicAdd(&smem->histogram[hot], total);",
            "      if (tx % kWarpSize == 0) atomicAdd(&smem->histogram[hot], total);\n    }",
        )
    )
    return (
        s[:a]
        + s[b:c]
        + f"""    const auto histogram = [&]<bool enabled>() {{
{pad(count + loop)}    }};
    const auto near_bin = extract_coarse_bin<kHistBits, true>(problem.in[{mid} + 1]);
    if (hot == near_bin) histogram.template operator()<true>();
    else histogram.template operator()<false>();
"""
        + s[d:]
    )


def reserve(s, which):
    start = s.index("    const auto collect =", s.index("struct TopKRegister"))
    end = s.index("    // Phase 4: Handle ties.", start)
    code = s[start:end]
    for kind in which:
        code = code.replace(
            f"atomicAdd(&smem->count_{kind}, 1)", f"reserve_wave(&smem->count_{kind})"
        )
    return (
        s[:start]
        + """    // All active lanes in this branch reserve from the same counter.
    const auto reserve_wave = [&](uint32_t* counter) -> uint32_t {
      const unsigned long long mask = __ballot(1);
      const uint32_t lane = tx % 64;
      const uint32_t leader = __ffsll(mask) - 1;
      const uint32_t start = lane == leader ? atomicAdd(counter, __popcll(mask)) : 0;
      return __shfl(start, leader, 64) + __popcll(mask & ((1ull << lane) - 1));
    };
"""
        + code
        + s[end:]
    )


save("s42", reg_gate(s36), "gate local register counts with nearby key")
save(
    "s43", reserve(s36, ["gt"]), "wave allocation for strictly greater register entries"
)
save("s44", reserve(s36, ["eq"]), "wave allocation for equal register entries")
save("s45", reserve(s36, ["gt", "eq"]), "wave allocation for both register counters")
save(
    "s46",
    reserve(reg_gate(s36), ["gt"]),
    "gate and wave allocate greater register entries",
)


# Isolate choice of bitwise representative from choice of histogram bucket.
def middle_bits(s):
    return s.replace(
        "    const auto sample = __shfl(probe, lane, 32);",
        """    const auto alternate = __shfl(probe, 16, 32);
    const auto first_sample = __shfl(probe, lane, 32);
    const auto sample = __shfl(key, 16, 32) == __shfl(key, lane, 32) ? alternate : first_sample;""",
    )


s40 = distributed(s36, 4)
save(
    "s47",
    middle_bits(distributed(s36, 32)),
    "prefer a central raw representative from the same coarse bucket",
)
save("s48", reg_gate(s40), "four probe groups and the short-row gate")
save(
    "s49",
    reserve(s40, ["gt"]),
    "four probe groups and wave reservations above the cutoff",
)
save("s50", reserve(s40, ["gt", "eq"]), "four probe groups and both wave reservations")
save(
    "s51",
    reserve(reg_gate(s40), ["gt"]),
    "four probe groups and gated strict wave reservations",
)
# Branch control: keep the original register paths.
save("s52", distributed(s35, 4), "four probe groups and original register paths")


def reg_keys(text, packed=False):
    a = text.index("    const auto count_bin =")
    b = text.index("    // Phase 4: Handle ties.", a)
    piece = text[a:b]
    raw = "extract_coarse_bin<kHistBits, true>"
    piece = piece.replace(
        "count_bin = [&](float val, uint32_t idx)",
        "count_bin = [&](uint32_t bin, uint32_t idx)",
    )
    piece = piece.replace("      const auto bin = " + raw + "(val);\n", "")
    if packed:
        piece = piece.replace(
            "    vec_t local_vecs",
            "    uint32_t saved[kLocalVecs][kVecSize / 2];\n    vec_t local_vecs",
        )
        store = """        if (j % 2 == 0) saved[i][j / 2] = key;
        else saved[i][j / 2] |= key << 16;"""
        load = "(saved[i][j / 2] >> ((j % 2) * 16)) & 4095u"
    else:
        piece = piece.replace(
            "    vec_t local_vecs",
            "    uint32_t saved[kLocalVecs][kVecSize];\n    vec_t local_vecs",
        )
        store = "        saved[i][j] = key;"
        load = "saved[i][j]"
    piece = piece.replace(
        "for (uint32_t j = 0; j < kVecSize; ++j)\n        count_bin(local_vecs[i][j], vi * kVecSize + j);",
        """for (uint32_t j = 0; j < kVecSize; ++j) {
        const auto key = extract_coarse_bin<kHistBits, true>(local_vecs[i][j]);
"""
        + store
        + """
        count_bin(key, vi * kVecSize + j);
      }""",
    )
    piece = piece.replace(
        "count_bin(problem.in[idx], idx);", f"count_bin({raw}(problem.in[idx]), idx);"
    )
    piece = piece.replace(
        "collect = [&](float val, uint32_t idx)",
        "collect = [&](float val, uint32_t idx, uint32_t bin)",
    )
    piece = piece.replace(
        "      const auto bin = kExactLowIdx ? " + raw + "(val) : 0;\n", ""
    )
    piece = piece.replace(
        "collect(local_vecs[i][j], base + j);",
        f"collect(local_vecs[i][j], base + j, {load});",
    )
    piece = piece.replace(
        "collect(problem.in[idx], idx);",
        f"collect(problem.in[idx], idx, {raw}(problem.in[idx]));",
    )
    return text[:a] + piece + text[b:]


def fast_reg_keys(text):
    a = text.index("    const auto pivot =", text.index("struct TopKRegister"))
    b = text.index("    // Phase 4: Handle ties.", a)
    demo = compact(s10)
    lo = demo.index("    const auto stream_key =")
    hi = demo.index("    const auto m =", lo)
    expr = "extract_coarse_bin<kHistBits, true>"
    return (
        text[:a]
        + demo[lo:hi].replace("stream_key", "register_key")
        + text[a:b].replace(expr, "register_key")
        + text[b:]
    )


def near_both(s):
    return reg_gate(s).replace(
        "    if (hot == near_bin) histogram",
        f"""    const auto prev_bin = extract_coarse_bin<kHistBits, true>(problem.in[{mid} - 1]);
    if (hot == near_bin || hot == prev_bin) histogram""",
    )


save("s53", reg_keys(s40), "keep register keys across the threshold scan")
save("s54", reg_keys(s40, True), "two saved keys per register")
save("s55", fast_reg_keys(s40), "register key correction after half conversion")
save("s56", fast_reg_keys(reg_keys(s40)), "save corrected register keys")
save("s57", near_both(s40), "allow either adjacent key to confirm the register pivot")


def direct_masks(text, include_ties=False, normal_bound=False):
    """Keep one byte per vector. A mask is private until tie handling is done."""
    # Use a bit of count_above only for the register path. K <= 2048.
    text = text.replace(
        "template <bool kExactLowIdx = false>\n  SGL_DEVICE static bool\n  find_threshold",
        "template <bool kExactLowIdx = false, bool kFlagComplete = false>\n  SGL_DEVICE static bool\n  find_threshold",
    ).replace(
        "smem->count_above = above;",
        """// The top bit means every item in the threshold bin wins.
        smem->count_above = above | (kFlagComplete && above + orig[i] == topk ? 0x80000000u : 0u);""",
        1,
    )
    start = text.index("struct TopKRegister")
    end = text.index("// Streaming path", start)
    body = text[start:end]
    body = body.replace(
        "static void forward(const TopKProblem problem, void* _smem,",
        "static bool forward(const TopKProblem problem, int32_t* output, void* _smem,",
    ).replace("find_threshold<kExactLowIdx>", "find_threshold<kExactLowIdx, true>")
    cut = body.index("      return;", body.index("// Phase 2:"))
    old = body[body.index("    // Phase 3:", cut) : body.index("\n  }\n};", cut)]
    decl = """
    const uint32_t tagged = smem->count_above;
    const bool complete = (tagged >> 31) != 0;
"""
    if include_ties:
        decl += "    const unsigned above = tagged & 0x7fffffffu;\n"
    eq = (
        """        if (!complete && bin == threshold) {
          const auto slot = atomicAdd(&smem->count_eq, 1);
          smem->tie.values[slot] = {v, idx};
        }
"""
        if include_ties
        else ""
    )
    win = (
        "bin > threshold || (complete && bin == threshold)"
        if include_ties
        else "bin >= threshold"
    )
    prepare = ""
    classify = "const auto bin = extract_coarse_bin<kHistBits, true>(v);"
    if normal_bound:
        prepare = """    const bool normal = (threshold > 0x040 && threshold < 0x7c0) ||
                        (threshold > 0x840 && threshold < 0xfbf);
    const auto open = threshold < 0x800;
    const auto lo = __uint_as_float(__float_as_uint(coarse_bin_lower_bound<kHistBits>(threshold)) - open);
    const auto hi = __uint_as_float(__float_as_uint(coarse_bin_lower_bound<kHistBits>(threshold + 1)) - open);
"""
        classify = """const auto bin = normal ? (v >= hi ? threshold + 1 : v >= lo ? threshold : threshold - 1)
                                : extract_coarse_bin<kHistBits, true>(v);"""
    loop = (
        """    // The histogram proves that all equal scores fit the tie storage.
    const auto threshold = smem->threshold_bin;
"""
        + prepare
        + """    uint32_t local[kLocalVecs] = {};
#pragma unroll
    for (uint32_t i = 0; i < kLocalVecs; ++i) {
      const auto vi = tx + kBlockSize * i;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        const auto idx = vi * kVecSize + j;
        if (idx < left_skip || idx >= problem.seq_len) continue;
        const auto v = vi < num_full ? local_vecs[i][j] : problem.in[idx];
        """
        + classify
        + "\n"
        + eq
        + """        if ("""
        + win
        + """) local[i] |= 1u << j;
      }
    }
"""
    )
    if include_ties:
        loop += """    if (!complete) {
      __syncthreads();
      handle_tie<true>(smem->tie.values, problem, above, smem->count_eq,
                       problem.topk - above, &smem->tie.handle);
      // Keep the winner masks private until all users of the union finish.
      __syncthreads();
    }
"""
    loop += """    // Vector order is strided in registers and contiguous in LDS.
    auto* bytes = reinterpret_cast<unsigned char*>(smem->histogram);
#pragma unroll
    for (uint32_t i = 0; i < kLocalVecs; ++i) bytes[tx + kBlockSize * i] = local[i];
    __syncthreads();
"""
    if include_ties:
        loop += """    if (!complete) {
      for (auto pos = above + tx; pos < problem.topk; pos += kBlockSize) {
        const uint32_t idx = problem.out[pos] - problem.bias;
        const auto bit = (idx / 4) * 8 + idx % 4;
        atomicOr(&smem->histogram[bit / 32], 1u << (bit % 32));
      }
      __syncthreads();
    }
"""
    loop += """    using Packed = std::conditional_t<kLocalVecs == 2, uint16_t, uint32_t>;
    Packed frag;
    __builtin_memcpy(&frag, bytes + tx * kLocalVecs, sizeof(frag));
    uint32_t word = frag;
    auto pos = block_rank(__popc(word), smem->warp_sum).before;
    while (word) {
      const uint32_t bit = __ffs(word) - 1;
      const auto idx = tx * kLocalVecs * 4 + (bit / 8) * 4 + bit % 4;
      output[pos++] = static_cast<int32_t>(idx) + problem.bias;
      word &= word - 1;
    }
    return true;
"""
    if not include_ties:
        loop = (
            "    if (complete) {\n"
            + pad(loop)
            + "    }\n"
            + old
            + "\n    return false;\n"
        )
    body = (
        body[:cut]
        + "      return false;\n"
        + decl
        + loop
        + "  }\n};\n\n// ---------------------------------------------------------------------------\n"
    )
    text = text[:start] + body + text[end:]
    for n in ("2", "4"):
        call = f"Register{n}::forward<kPDL, kExactLowIdx>(problem, &smem, rem);"
        assert text.count(call) == 1
        text = text.replace(
            call,
            f"if (Register{n}::forward<kPDL, kExactLowIdx>(problem, out, &smem, rem)) return;",
        )
    return text


save("s58", direct_masks(s40), "vector masks for complete register buckets")
save("s59", direct_masks(s40, True), "merge only tie winners into vector masks")
save(
    "s60",
    direct_masks(near_both(s40), True),
    "guarded register aggregation and vector masks",
)
save(
    "s61",
    direct_masks(distributed(s35, 4), True),
    "vector masks without register aggregation",
)
save("s62", direct_masks(s40, True, True), "classify masks by fp32 cutoffs")


def keep_masks_keys(text):
    # Store a key even for ignored leading elements. No tally until left_skip.
    a = text.index("    vec_t local_vecs", text.index("struct TopKRegister"))
    b = text.index("    if (!complete) {", a)
    body = text[a:b].replace(
        "    vec_t local_vecs",
        "    uint32_t saved[kLocalVecs][kVecSize];\n    vec_t local_vecs",
    )
    body = body.replace("count_bin = [&](float val,", "count_bin = [&](uint32_t bin,")
    body = body.replace(
        "        const auto bin = extract_coarse_bin<kHistBits, true>(val);\n", ""
    )
    body = body.replace(
        """for (uint32_t j = 0; j < kVecSize; ++j)
          count_bin(local_vecs[i][j], vi * kVecSize + j);""",
        """for (uint32_t j = 0; j < kVecSize; ++j) {
          const auto key = extract_coarse_bin<kHistBits, true>(local_vecs[i][j]);
          saved[i][j] = key;
          count_bin(key, vi * kVecSize + j);
        }""",
    )
    body = body.replace(
        "count_bin(problem.in[idx], idx);",
        "count_bin(extract_coarse_bin<kHistBits, true>(problem.in[idx]), idx);",
    )
    body = body.replace(
        "const auto bin = extract_coarse_bin<kHistBits, true>(v);",
        "const auto bin = vi < num_full ? saved[i][j] : extract_coarse_bin<kHistBits, true>(v);",
    )
    assert "saved[i][j] = key" in body
    return text[:a] + body + text[b:]


def reg_tail(text):
    a = text.index("    vec_t local_vecs", text.index("struct TopKRegister"))
    b = text.index("    if (!complete) {", a)
    body = text[a:b].replace(
        """      if (vi >= num_full) break;
      local_vecs[i].load(problem.in, vi);""",
        """      if (vi < num_full) local_vecs[i].load(problem.in, vi);
      else {
        local_vecs[i].fill(0.0f);
        if (vi == num_full) {
#pragma unroll
          for (uint32_t j = 0; j < kVecSize; ++j)
            if (j < tail) local_vecs[i][j] = problem.in[tail_start + j];
        }
      }""",
    )
    body = body.replace(
        "        if (vi >= num_full) break;",
        "        if (vi * kVecSize >= problem.seq_len) break;",
    )
    body = body.replace(
        "          if (idx < left_skip) return;",
        "          if (idx < left_skip || idx >= problem.seq_len) return;",
    )
    body = (
        body[: body.index("      if (tx >= kBlockSize - tail)")]
        + body[body.index("      if constexpr (enabled)") :]
    )
    body = body.replace(
        "vi < num_full ? local_vecs[i][j] : problem.in[idx]", "local_vecs[i][j]"
    )
    body = body.replace(
        "vi < num_full ? saved[i][j] : extract_coarse_bin<kHistBits, true>(v)",
        "saved[i][j]",
    )
    left = text.index("    // A vector", text.index("struct TopKRegister"))
    right = text.index("    const uint32_t num_full", left)
    assert "local_vecs[i].fill" in body and "idx >= problem.seq_len) return" in body
    return (
        text[:left]
        + """    // Only full vectors use the wide load. One owner reads the final
    // partial vector by scalar loads and pads unused lanes in registers.
"""
        + text[right:a]
        + body
        + text[b:]
    )


s60 = direct_masks(near_both(s40), True)
save("s63", keep_masks_keys(s60), "retain full-vector keys for mask generation")
save(
    "s64",
    s60.replace(
        "bin > threshold || (complete && bin == threshold)",
        "bin >= threshold + !complete",
    ),
    "inclusive cutoff for direct mask winners",
)
save("s65", reg_tail(s60), "one vector owner reads the register tail")
save(
    "s66", reg_tail(keep_masks_keys(s60)), "retain all keys including the register tail"
)
