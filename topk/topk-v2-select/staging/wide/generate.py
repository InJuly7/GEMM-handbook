"""Compare the same aligned write in the packed and the 2048-key path."""

from pathlib import Path

src = Path("../src")
base = (src / "g18.cu").read_text()
write = (src / "ca5.cu").read_text()
marker = "      static_assert(k==threads*2);"


def split(s):
    assert s.count(marker) == 1
    a = s.index(marker)
    b = s.index("      return;", a)
    return s[:a], s[a:b], s[b:]


head, _, tail = split(base)
combined = head + split(write)[1] + tail
combined = combined.replace("g18.cu", "g20.cu").replace(
    "g18 | bz4 locally count frequent bin", "g20 | g18 aligned int32x4 output from ca5"
)
(src / "g20.cu").write_text(combined)
