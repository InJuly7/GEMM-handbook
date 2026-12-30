"""Coalesce four neighboring distances into two histogram words."""

from pathlib import Path

src = Path("../src")
base = (src / "g26.cu").read_text()


def change(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)


def emit(n, desc, decl, update, flush):
    s = change(
        base,
        "(guess>>1)==((upper-radix_key(probes[1]))>>1)",
        "(guess>>2)==((upper-radix_key(probes[1]))>>2)",
    )
    s = change(s, "uint32_t votes=0;", decl)
    s = change(
        s, "const bool same=(d>>1)==(hot>>1);", "const bool same=(d>>2)==(hot>>2);"
    )
    s = change(s, "votes+=uint32_t(same)<<((d&1u)*16);", update)
    s = change(
        s,
        "if (votes) atomicAdd(smem.packed+(hot>>1),votes);",
        flush
        + """
      const uint32_t first=(hot>>2)*2;
      if (lo) atomicAdd(smem.packed+first,lo);
      if (hi) atomicAdd(smem.packed+first+1,hi);""",
    )
    s = s.replace("g26.cu", n + ".cu").replace(
        "g26 | g25 skip candidate exchange on a cold sample", n + " | " + desc
    )
    (src / (n + ".cu")).write_text(s)


emit(
    "g30",
    "g26 four-key group with two 16-bit pairs",
    "uint32_t lo=0,hi=0;",
    """const uint32_t add=uint32_t(same)<<((d&1u)*16);
        lo+=(d&2u) ? 0u : add;
        hi+=(d&2u) ? add : 0u;""",
    "",
)
emit(
    "g31",
    "g30 four local byte counters before widening",
    """// Each thread observes at most twelve keys. No carry across bytes.
      static_assert(stripes*4<256);
      uint32_t votes=0;""",
    "votes+=uint32_t(same)<<((d&3u)*8);",
    """const uint32_t lo=(votes&255u)|((votes&0xff00u)<<8);
      const uint32_t hi=((votes>>16)&255u)|((votes>>8)&0xff0000u);""",
)
