"""Two one-change ablations from g26, preserving cc3 fallback behavior."""

from pathlib import Path

src = Path("../src")
g = (src / "g26.cu").read_text()


def emit(name, desc, old, new):
    assert g.count(old) == 1
    s = (
        g.replace(old, new)
        .replace("g26.cu", name + ".cu")
        .replace(
            "g26 | g25 skip candidate exchange on a cold sample", name + " | " + desc
        )
    )
    assert name + " | " in s
    (src / (name + ".cu")).write_text(s)


emit(
    "g28",
    "g26 require four paired matches",
    "__popcll(matches)>=8",
    "__popcll(matches)>=4",
)
old = """  #pragma unroll
  for (uint32_t p=tx;p<k;p+=threads)
    out[p]=offset+static_cast<int32_t>(physical(smem.edge[p]));"""
new = """  // Restore physical indices in groups of four only for aligned output.
  typedef int32_t Quad __attribute__((ext_vector_type(4),may_alias));
  if (!(reinterpret_cast<uintptr_t>(out)&15u)) {
    if (tx<k/4) {
      Quad values;
#pragma unroll
      for (uint32_t j=0;j<4;++j)
        values[j]=offset+static_cast<int32_t>(physical(smem.edge[4*tx+j]));
      reinterpret_cast<Quad*>(out)[tx]=values;
    }
  } else {
#pragma unroll
    for (uint32_t p=tx;p<k;p+=threads)
      out[p]=offset+static_cast<int32_t>(physical(smem.edge[p]));
  }"""
emit("g29", "g26 vector write for the generic path", old, new)
