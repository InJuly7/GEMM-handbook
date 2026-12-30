"""Optionally omit the lower half of the packed histogram when sampling predicts enough votes."""

from pathlib import Path

src = Path("../src")
base = (src / "g28.cu").read_text()


def edit(a, b):
    global base
    assert base.count(a) == 1
    base = base.replace(a, b)


edit("      uint32_t coverage=0;", "      uint32_t coverage=0, upper_count=0;")
edit(
    "        coverage+=__popcll(__ballot(distance<4096));",
    """        coverage+=__popcll(__ballot(distance<4096));
        upper_count+=__popcll(__ballot(distance<2048));""",
)
edit(
    "      if (!tx) smem.digit=coverage*length<128u*ties_left ? 0u : choice;",
    """      // 4098 requests the upper half only. The exact rank still guards completion.
      if (!tx) smem.digit=coverage*length<128u*ties_left ? 0u :
                         (upper_count*length>=GATE*ties_left ? 4098u : choice);""",
)
edit(
    "    const uint32_t hot=smem.digit-1;",
    """    const uint32_t hot=smem.digit-1;
    const uint32_t window=hot==4097u ? 2048u : 4096u;""",
)
edit(
    "if (d<4096) atomicAdd(smem.packed+(d>>1)",
    "if (d<window) atomicAdd(smem.packed+(d>>1)",
)
for n, g in [("g32", 192), ("g33", 320)]:
    s = (
        base.replace("GATE*", f"{g}u*")
        .replace("g28.cu", n + ".cu")
        .replace(
            "g28 | g26 require four paired matches",
            f"{n} | g28 omit low half when upper sample estimate reaches {g}/256 of quota",
        )
    )
    assert n + " | " in s
    (src / (n + ".cu")).write_text(s)
