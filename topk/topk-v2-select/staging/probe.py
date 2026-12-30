"""Variants of the compressed path of bs3. No changes to the selection launch."""

from pathlib import Path

src = Path("src/bs3.cu").read_text()


def save(key, label, s):
    lines = s.splitlines()
    lines[0] = lines[0].replace("bs3", key)
    lines[2] = f"// {key} | {label}"
    Path(f"src/{key}.cu").write_text("\n".join(lines) + "\n")


a = src.index("    // Reuse the histogram initialization barrier")
b = src.index("    smem.packed[tx]=", a)
direct = (src[:a] + src[b:]).replace(
    "    if (smem.digit) {\n    AlignedVector<float,4> cache",
    "    {\n    AlignedVector<float,4> cache",
)
save("g03", "bs3 attempt all eligible compressed rows", direct)
a = direct.index(
    "#pragma unroll\n      for (uint32_t j=0;j<4;++j) {\n        const uint32_t d=upper-radix_key(cache"
)
b = direct.index("    __syncthreads();", a)
update = direct[a:b]
c = direct.index("      __syncthreads();\n      const float cut=", b)
prefix = (
    direct[:a]
    + """    }
    // All padded positions are -inf, outside the eligible normal interval.
    uint32_t hits=0;
#pragma unroll
    for (uint32_t s=0;s<stripes;++s) {
#pragma unroll
      for (uint32_t j=0;j<4;++j) {
        const uint32_t delta=upper-radix_key(cache[s][j]);
        hits+=uint32_t(delta<2048);
      }
    }
    const auto covered=cache_rank(hits,smem.sums).total;
    if (covered>=ties_left) {
"""
)
hist = (
    """#pragma unroll
    for (uint32_t s=0;s<stripes;++s) {
"""
    + update
    + direct[b:c].replace("    if (rank.total>=ties_left) {\n", "")
)
exact = prefix + hist + direct[c:]
save("g04", "g03 count the full window before histogram atomics", exact)
# High half counts the exact top key, low half counts all keys in range.
fast = (
    prefix.replace(
        "hits+=uint32_t(delta<2048);",
        "hits+=uint32_t(delta<2048)+(uint32_t(delta==0)<<16);",
    ).replace(
        "if (covered>=ties_left) {",
        """if ((covered&65535u)>=ties_left) {
      if ((covered>>16)>=ties_left) {
        if (!tx) { smem.digit=upper; smem.remaining=ties_left; }
      } else {""",
    )
    + hist
    + "      }\n"
    + direct[c:]
)
save("g05", "g04 bypass histogram if the highest key fills the remaining rank", fast)
for n, groups in [("g06", 64), ("g07", 16)]:
    width = 64 // groups
    old = src.index(
        "      const auto pivot=",
        src.index("// Reuse the histogram initialization barrier"),
    )
    end = src.index("      AlignedVector<float,4> probes;", old)
    new = f"""      // Center one aligned group within each stratum, including the tail.
      const auto center=(2*(lane/{width})+1)*length/{2 * groups};
      const auto i=((center+pad)&~3u)-pad+4*(lane%{width});
"""
    save(n, f"bs3 spread 256 probes over {groups} groups", src[:old] + new + src[end:])
