"""Compress a frequent exact repair bin without dropping any votes."""

from pathlib import Path

base = Path("../src/bz4.cu").read_text()
begin = base.index(
    "#pragma unroll\n    for (uint32_t s=0;s<stripes;++s) {\n#pragma unroll\n      for (uint32_t j=0;j<4;++j) {\n        const uint32_t d=upper-radix_key(cache[s][j]);"
)
end = base.index("    __syncthreads();", begin)
old = base[begin:end]
probe = """      // A repeated in-window key is a candidate, never a threshold.
      const uint32_t guess=upper-radix_key(probes[0]);
      const auto matches=__ballot(guess<4096 && probes[0]==probes[1]);
      const uint32_t which=__ffsll(matches | (1ull<<63))-1;
      const uint32_t hot=__shfl(guess,which,64);
      if (!tx) smem.digit=coverage*length<128u*ties_left ? 0u :
                           (__popcll(matches)>=8 ? hot+1 : 4097u);"""
for n, desc, reduce in [
    ("g18", "locally count frequent bin", ""),
    (
        "g19",
        "reduce frequent bin in groups of 32",
        """      votes=sglang::device::warp::reduce_sum(votes);
""",
    ),
]:
    loop = old.replace("if (d<4096)", "votes+=d==hot;\n        if (d<4096 && d!=hot)")
    code = (
        """    const uint32_t hot=smem.digit-1;
    if (hot<4096) {
      uint32_t votes=0;
"""
        + loop
        + reduce
        + """      if ("""
        + ("!(tx%32) && " if reduce else "")
        + """votes) atomicAdd(smem.packed+(hot>>1),votes<<((hot&1u)*16));
    } else {
"""
        + old
        + """    }
"""
    )
    text = (base[:begin] + code + base[end:]).replace(
        "      if (!tx) smem.digit=coverage*length>=128u*ties_left;", probe
    )
    text = text.replace("bz4.cu", n + ".cu").replace(
        "bz4 | bz2 write aligned index pairs", n + " | bz4 " + desc
    )
    assert text.count(probe) == 1
    Path("../src/" + n + ".cu").write_text(text)
