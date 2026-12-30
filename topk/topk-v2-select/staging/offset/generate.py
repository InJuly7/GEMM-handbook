"""Narrow changes to emit_wide. The experimental probes are not normal launch ABI candidates."""

from pathlib import Path

root = Path(__file__).resolve().parents[1] / "src"
parent = (root / "cq1.cu").read_text()
old = "word == 0xffffffffu && (reinterpret_cast<uintptr_t>(out+pos) & 15u)==0"
store = "*reinterpret_cast<int4*>(out+pos+k) = make_int4(v,v+1,v+2,v+3);"
assert parent.count(old) == parent.count(store) == 1
prefix = parent.replace(old, "word == 0xffffffffu")
versions = {}
versions["g38"] = prefix.replace(
    store,
    """const auto pack=make_int4(v,v+1,v+2,v+3);
          __builtin_memcpy(out+pos+k,&pack,sizeof(pack));""",
)
head = prefix.index("#pragma unroll", prefix.index("if (word == 0xffffffffu)"))
tail = prefix.index("        pos += 32;", head)
versions["g39"] = (
    prefix[:head]
    + """        const uint32_t lead = (-(reinterpret_cast<uintptr_t>(out+pos)>>2)) & 3u;
        if (lead) {
#pragma unroll
          for (uint32_t t=0;t<4;++t) {
            const uint32_t k=t<lead?t:28+t;
            out[pos+k]=offset+static_cast<int32_t>(begin+k);
          }
        }
#pragma unroll
        for (uint32_t t=0;t<8;++t) {
          const uint32_t k=lead+4*t;
          if (k<=28) {
            const int32_t v=offset+static_cast<int32_t>(begin+k);
            *reinterpret_cast<int4*>(out+pos+k)=make_int4(v,v+1,v+2,v+3);
          }
        }
"""
    + prefix[tail:]
)
versions["g40"] = (
    prefix[:head]
    + """#pragma unroll
        for (uint32_t k=0; k<32; ++k)
          out[pos+k]=offset+static_cast<int32_t>(begin+k);
"""
    + prefix[tail:]
)
for probe, src in [("g41", parent), ("g42", versions["g38"])]:
    # The benchmark alone uses topk as output pitch. K is always 2048.
    s = src.replace("const auto topk = params.topk;", "const auto topk = kMaxTopK;")
    s = s.replace(
        "bx * static_cast<int64_t>(topk);", "bx * static_cast<int64_t>(params.topk);"
    )
    s = s.replace(
        "static_cast<int64_t>(row) * kMaxTopK;",
        "static_cast<int64_t>(row) * params.topk;",
    )
    assert s.count("params.topk;") == 1 and s.count("params.topk);") == 1
    versions[probe] = s
for (n, s), title in zip(
    versions.items(),
    [
        "unaligned memcpy",
        "peel full words",
        "unroll scalar full words",
        "probe only: cq1 topk as pitch, fixed K=2048",
        "probe only: g38 topk as pitch, fixed K=2048",
    ],
):
    yield_text = s.replace("cq1.cu", n + ".cu").replace(
        "cq1 | ck5 read marker directly", n + " | " + title
    )
    if __name__ == "__main__":
        (root / (n + ".cu")).write_text(yield_text)
    else:
        assert (root / (n + ".cu")).read_text() == yield_text
