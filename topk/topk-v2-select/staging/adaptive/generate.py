"""Run from staging/ to build gates based on the g07 sample."""

from pathlib import Path

src = Path("src/g07.cu").read_text()
old = "      if (!tx) smem.digit=coverage*length>=128u*ties_left;"
assert src.count(old) == 1


def save(n, label, gate):
    lines = src.replace(old, gate).splitlines()
    lines[0] = lines[0].replace("g07", n)
    lines[2] = f"// {n} | {label}"
    Path(f"src/{n}.cu").write_text("\n".join(lines) + "\n")


save("g12", "g07 accept 5/8 of the required sample count", old.replace("128u", "160u"))
gate = """      // Only borderline estimates fetch another 768 aligned positions.
      const auto scaled=coverage*length;
      bool accept=scaled>=256u*ties_left;
      if (!accept && scaled>=128u*ties_left) {
        AlignedVector<float,4> more[3];
#pragma unroll
        for (uint32_t s=0;s<3;++s) {
          LOAD
          more[s].load(in+physical(coord));
        }
#pragma unroll
        for (uint32_t s=0;s<3;++s) {
#pragma unroll
          for (uint32_t j=0;j<4;++j)
            coverage+=__popcll(__ballot(upper-radix_key(more[s][j])<2048));
        }
        accept=coverage*length>=832u*ties_left;
      }
      if (!tx) smem.digit=accept;"""
save(
    "g13",
    "g07 use 1024 probes in the ambiguous zone",
    gate.replace("LOAD", "const auto coord=i+16u*(s+1);"),
)
save(
    "g14",
    "g13 spread the three extra probes within each stratum",
    gate.replace(
        "LOAD",
        """const auto pos=(8*(lane/4)+(s==0 ? 1 : s==1 ? 3 : 7))*length/128;
          const auto coord=((pos+pad)&~3u)-pad+4*(lane%4);""",
    ),
)
