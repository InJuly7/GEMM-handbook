"""Keep cc3 fallback fixed. Compare block and wave-local exact-bin counting."""

from pathlib import Path

src = Path("../src")


def cut(n):
    text = (src / (n + ".cu")).read_text()
    anchor = "      bins_here[j]=smem.edge[tx*items+j];"
    assert text.count(anchor) == 1
    h, t = text.split(anchor)
    return h, anchor + t


head, end = cut("g22")
_, tail = cut("cc3")
assert end == cut("bs3")[1]


def emit(s, name, subtitle):
    s = s.replace("g22.cu", name + ".cu").replace(
        "g22 | g21 detect equal packed word instead of equal key",
        name + " | " + subtitle,
    )
    assert name + " | " in s
    (src / (name + ".cu")).write_text(s + tail)


emit(head, "g25", "cc3 generic path with g22 compressed cache")
begin = head.index("      const uint32_t which=__ffsll(matches")
end = head.index("    }\n    // At most 12288", begin)
cheap = """      uint32_t choice=4097u;
      if (__builtin_expect(__popcll(matches)>=8,0)) {
        const uint32_t which=__ffsll(matches)-1;
        choice=__shfl(guess,which,64)+1;
      }
      if (!tx) smem.digit=coverage*length<128u*ties_left ? 0u : choice;
"""
emit(
    head[:begin] + cheap + head[end:],
    "g26",
    "g25 skip candidate exchange on a cold sample",
)
start = head.index("      // A repeated in-window")
local = (
    head[:start]
    + """      if (!tx) smem.digit=coverage*length>=128u*ties_left;
"""
    + head[end:]
)
a = local.index("    const uint32_t hot=smem.digit-1;")
b = local.index("      uint32_t votes=0;", a)
wave = """    // Every wave may choose a different word. All updates are atomic.
    const uint32_t guess=upper-radix_key(cache[0][0]);
    const uint32_t other=upper-radix_key(cache[0][1]);
    const auto matches=__ballot(guess<4096 && (guess>>1)==(other>>1));
    if (__builtin_expect(__popcll(matches)>=8,0)) {
      const uint32_t hot=__shfl(guess,__ffsll(matches)-1,64);
"""
emit(
    local[:a] + wave + local[b:],
    "g27",
    "g25 classify each wave from the first cached stripe",
)
