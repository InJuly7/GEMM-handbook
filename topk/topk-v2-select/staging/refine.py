"""Follow up on the stratum size with a fixed table of alternative gates."""

from pathlib import Path

src = Path("src/g07.cu").read_text()


def save(n, label, s):
    lines = s.splitlines()
    lines[0] = lines[0].replace("g07", n)
    lines[2] = "// " + n + " | g07 " + label
    Path("src", n + ".cu").write_text("\n".join(lines) + "\n")


for n, k in [("g08", 256), ("g09", 224)]:
    save(
        n,
        f"require estimated population >= {k}/256 of remaining rank",
        src.replace(
            "coverage*length>=128u*ties_left", f"coverage*length>={k}u*ties_left"
        ),
    )
op = "        if (d<2048) atomicAdd(smem.packed+d,1u);"
assert src.count(op) == 1
save(
    "g10",
    "combine peak-key collisions by wave",
    src.replace(
        op,
        """        const auto peak=__ballot(d==0);
        if (d==0) {
          if (tx%64==uint32_t(__ffsll(peak)-1)) atomicAdd(smem.packed,__popcll(peak));
        } else if (d<2048) atomicAdd(smem.packed+d,1u);""",
    ),
)
save(
    "g11",
    "coalesce matches with the first in-range key by wave",
    src.replace(
        op,
        """        const auto valid=__ballot(d<2048);
        if (valid) {
          const uint32_t leader=__ffsll(valid)-1;
          const auto key=__shfl(d,leader,64);
          const auto same=__ballot(d==key);
          if (d<2048 && (d!=key || tx%64==leader))
            atomicAdd(smem.packed+d,d==key ? __popcll(same) : 1u);
        }""",
    ),
)
